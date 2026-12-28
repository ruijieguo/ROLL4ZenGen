import inspect
import json
import math
import os
import re
import shutil
import threading
import time
import uuid
from functools import partial
from typing import Dict, Optional, Union, List

import ray
import torch
from codetiming import Timer
from tqdm import tqdm

from roll.configs.worker_config import WorkerConfig
from roll.distributed.executor.worker import Worker
from roll.distributed.scheduler.decorator import Dispatch, register
from roll.distributed.scheduler.protocol import DataProto
from roll.distributed.strategy.factory import create_strategy
from roll.distributed.strategy.strategy import InferenceStrategy, TrainStrategy
from roll.models.model_providers import (
    default_actor_model_provider,
    default_diffusion_model_provider,
    default_reward_model_provider,
    default_value_model_provider,
)
from roll.platforms import current_platform
from roll.utils.checkpoint_manager import download_model, get_latest_ckpt
from roll.utils.context_managers import state_offload_manger, log_gpu_memory_usage
from roll.utils.dynamic_batching import make_mini_batch_iter_for_dynamic_batching
from roll.utils.functionals import agg_loss, append_to_dict, compute_approx_kl, flatten_sum, masked_mean, postprocess_generate, reduce_metrics
from roll.utils.nccl_suspend import resume_nccl_communicators
from roll.utils.offload_states import OffloadStateType


_HF_PUBLISHED_MARKER = ".rise_hf_published.json"
_CKPT_STEP_RE = re.compile(r"^checkpoint-(\d+)$")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _pin_text_active(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if stripped.isascii() and stripped.isdigit():
        pid = int(stripped)
        return True if pid <= 0 else _pid_alive(pid)
    try:
        obj = json.loads(stripped)
    except ValueError:
        return True
    if not isinstance(obj, dict):
        return True
    has_pid = "pid" in obj
    has_exp = "expires_at" in obj
    if not has_pid and not has_exp:
        return True
    now = time.time()
    if has_pid:
        pid = obj.get("pid")
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            return True
        if _pid_alive(pid):
            return True
    if has_exp:
        exp = obj.get("expires_at")
        if isinstance(exp, bool) or not isinstance(exp, (int, float)) or not math.isfinite(exp):
            return True
        if exp > now:
            return True
    return False


def _pin_entry_active(parent_path: str, name: str) -> bool:
    target = os.path.join(parent_path, name)
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if os.path.islink(target):
        return True
    if os.path.isfile(target):
        try:
            with open(target, "r", encoding="utf-8") as fh:
                return _pin_text_active(fh.read(65536))
        except OSError:
            return True
    if os.path.isdir(target):
        try:
            for child in os.listdir(target):
                if _pin_entry_active(target, child):
                    return True
            return False
        except OSError:
            return True
    return st is not None


def _is_checkpoint_pinned(step: int, ckpt_dirs: List[str], work_root: Optional[str] = None) -> bool:
    ckpt_name = f"checkpoint-{step}"
    for ckpt_dir in ckpt_dirs:
        if os.path.exists(ckpt_dir) and _pin_entry_active(ckpt_dir, ".rise-pin"):
            return True
    resolved_root = work_root if work_root is not None else os.environ.get("RISE_WORK_ROOT", "")
    if not resolved_root:
        return False
    pins_dir = os.path.join(resolved_root, ".pins")
    if not os.path.lexists(pins_dir):
        return False
    if os.path.islink(pins_dir) or not os.path.isdir(pins_dir):
        return True
    root_real = os.path.realpath(resolved_root)
    rel_keys = []
    for ckpt_dir in ckpt_dirs:
        rel = os.path.relpath(os.path.realpath(ckpt_dir), root_real)
        if rel != ".." and not rel.startswith(".." + os.sep):
            rel_keys.append(rel.replace(os.sep, "__"))
    try:
        entries = os.listdir(pins_dir)
    except OSError:
        return True
    for entry in entries:
        matches = (
            entry == ckpt_name
            or entry.endswith(f"__{ckpt_name}")
            or any(key == entry or key.startswith(f"{entry}__") for key in rel_keys)
        )
        if matches and _pin_entry_active(pins_dir, entry):
            return True
    return False


def _is_hf_only_config(pipeline_config, worker_config=None) -> bool:
    cfg_source = worker_config if worker_config is not None else getattr(pipeline_config, "actor_train", None)
    if cfg_source is None:
        return False
    training_args = getattr(cfg_source, "training_args", None)
    strategy_args = getattr(cfg_source, "strategy_args", None)
    strategy_cfg = getattr(strategy_args, "strategy_config", None) or {}
    save_hf = bool(
        strategy_cfg["save_hf_model"]
        if "save_hf_model" in strategy_cfg
        else getattr(training_args, "save_hf_model", False)
    )
    save_only = bool(
        strategy_cfg["save_only_model"]
        if "save_only_model" in strategy_cfg
        else getattr(training_args, "save_only_model", False)
    )
    return save_hf and save_only


def _atomic_write_json(path: str, payload: Dict) -> None:
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    tmp_path = f"{path}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write((json.dumps(payload, sort_keys=True) + "\n").encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _validate_resume_weights_only_hf(load_dir: str, pipeline_config, worker_config) -> None:
    if getattr(pipeline_config, "use_critic", False):
        raise RuntimeError("resume_weights_only_hf does not support use_critic=True")
    if getattr(worker_config.model_args, "lora_target", None):
        raise RuntimeError("resume_weights_only_hf does not support LoRA (lora_target is set)")
    if not os.path.isdir(load_dir):
        raise RuntimeError(f"resume_weights_only_hf checkpoint directory does not exist: {load_dir}")
    forbidden_names = {
        "adapter_config.json",
        "adapter_layout.json",
        "adapter_model.safetensors",
        "adapter_model.bin",
    }
    for root, dirs, files in os.walk(load_dir):
        for name in (*files, *dirs):
            if name in forbidden_names:
                raise RuntimeError(
                    f"resume_weights_only_hf rejects adapter checkpoint containing {name}: "
                    f"{os.path.join(root, name)}"
                )
    has_safetensors = any(
        name.endswith(".safetensors") and os.path.isfile(os.path.join(load_dir, name))
        for name in os.listdir(load_dir)
    )
    if not has_safetensors:
        raise RuntimeError(f"resume_weights_only_hf found no .safetensors files in {load_dir}")


def _is_reference_worker_config(worker_config, pipeline_config) -> bool:
    if worker_config is None:
        return False

    actor_train_cfg = getattr(pipeline_config, "actor_train", None)
    student_train_cfg = getattr(pipeline_config, "student_train", None)
    worker_name = getattr(worker_config, "name", None)
    if (
        worker_config is actor_train_cfg
        or worker_config is student_train_cfg
        or worker_name in ("actor_train", "student_train")
    ):
        return False

    ref_names = {"reference"}
    ref_cfg = getattr(pipeline_config, "reference", None)
    if ref_cfg is not None and ref_cfg is not actor_train_cfg and ref_cfg is not student_train_cfg:
        if worker_config is ref_cfg:
            return True
        ref_cfg_name = getattr(ref_cfg, "name", None)
        if isinstance(ref_cfg_name, str) and ref_cfg_name:
            ref_names.add(ref_cfg_name)

    for attr in ("_reference_configs", "reference_configs"):
        ref_cfgs = getattr(pipeline_config, attr, None)
        if isinstance(ref_cfgs, dict):
            items = ref_cfgs.items()
        elif isinstance(ref_cfgs, (list, tuple, set)):
            items = ((None, rc) for rc in ref_cfgs)
        else:
            continue
        for key, rc in items:
            if rc is None or rc is actor_train_cfg or rc is student_train_cfg:
                continue
            if worker_config is rc:
                return True
            if isinstance(key, str) and key:
                ref_names.add(key)
            rc_name = getattr(rc, "name", None)
            if isinstance(rc_name, str) and rc_name:
                ref_names.add(rc_name)

    if isinstance(worker_name, str) and worker_name and worker_name in ref_names:
        return True

    strategy_args = getattr(worker_config, "strategy_args", None)
    strategy_name = getattr(strategy_args, "strategy_name", None)
    if isinstance(strategy_name, str) and strategy_name.endswith("_infer"):
        return True

    return False


class ActorWorker(Worker):
    # LoRA adapter whose weights are broadcast to the rollout side on model_update.
    rollout_adapter_name: str = "default"

    def __init__(self, worker_config: WorkerConfig):
        super().__init__(worker_config=worker_config)
        self.tokenizer = None
        self.strategy: TrainStrategy = None
        self._logprobs_cache = {}
        self._inflight_upload_lock = threading.Lock()
        self._inflight_upload_steps = {}
        self._failed_upload_errors = {}

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def initialize(self, pipeline_config):
        resume_weights_only_hf = bool(getattr(pipeline_config, "resume_weights_only_hf", False))
        resume_from_checkpoint = getattr(pipeline_config, "resume_from_checkpoint", False)
        auto_resume = getattr(pipeline_config, "auto_resume", False)
        resume_requested = bool(resume_from_checkpoint or auto_resume)
        is_reference_worker = _is_reference_worker_config(self.worker_config, pipeline_config)
        load_dir = None
        if not is_reference_worker and resume_requested:
            ckpt_uri = None
            if auto_resume or resume_from_checkpoint is True:
                ckpt_uri = get_latest_ckpt(pipeline_config.checkpoint_config)
            if ckpt_uri is None and isinstance(resume_from_checkpoint, str):
                ckpt_uri = resume_from_checkpoint
            if ckpt_uri:
                load_dir = download_model(ckpt_uri)

        if resume_weights_only_hf and not is_reference_worker:
            if not load_dir:
                raise ValueError(
                    "resume_weights_only_hf=True requires a resolved checkpoint directory "
                    "(via resume_from_checkpoint or auto_resume)"
                )
            _validate_resume_weights_only_hf(load_dir, pipeline_config, self.worker_config)
            self.worker_config.model_args.model_name_or_path = load_dir

        super().initialize(pipeline_config)

        if is_reference_worker and (resume_requested or resume_weights_only_hf):
            self.logger.info(
                f"{self.worker_name} keeps frozen base weights from "
                f"{self.worker_config.model_args.model_name_or_path} (ignoring checkpoint resume)"
            )

        self.strategy = create_strategy(worker=self)

        if self.worker_config.model_args.model_type == "diffusion_model":
            self.strategy.initialize(
                model_provider=partial(
                    default_diffusion_model_provider,
                    diffusion_model_variant=self.pipeline_config.diffusion_model_variant,
                )
            )
        else:
            self.strategy.initialize(model_provider=default_actor_model_provider)

        self.tokenizer = self.strategy.tokenizer
        if load_dir and not is_reference_worker:
            if resume_weights_only_hf:
                self.strategy.verify_full_weights_match_masters()
                self.logger.info(
                    f"{self.worker_name} resumed weights-only HF from {load_dir}: "
                    "optimizer_reset=true, rng_reset=true"
                )
            else:
                self.strategy.load_checkpoint(load_dir=load_dir, tag="checkpoint")
        self.logger.info(f"{self.worker_name} initialized")

        self.strategy.offload_states()

    @register(dispatch_mode=Dispatch.DP_MP_COMPUTE, trace=True, prefetch=True, to_remote=False)
    def train_step(self, data: DataProto):
        """
        return DataProto(meta_info={'metrics': metrics})
        """
        global_step = data.meta_info.get("global_step", 0)
        is_offload_states = data.meta_info.get("is_offload_states", True)
        metrics = {}
        self.logger.info(f"{self.worker_name} generate global step {global_step}")

        with state_offload_manger(
            strategy=self.strategy,
            metrics=metrics,
            metric_infix=f"{self.cluster_name}/train_step",
            is_offload_states=is_offload_states,
            load_kwargs={"include": [OffloadStateType.model_params, OffloadStateType.other_params]},
        ):
            data = data.to(current_platform.device_type)
            per_device_train_batch_size = self.worker_config.training_args.per_device_train_batch_size
            backward_batch_size = (
                    per_device_train_batch_size * self.worker_config.training_args.gradient_accumulation_steps
            )
            one_step = bool(getattr(self.pipeline_config, "one_optimizer_step_per_rollout", False))
            if one_step and not self.worker_config.use_dynamic_batching_in_train:
                raise ValueError(
                    "one_optimizer_step_per_rollout=True requires use_dynamic_batching_in_train=True"
                )
            if self.worker_config.use_dynamic_batching_in_train:
                if one_step:
                    ga_steps = int(data.meta_info["num_micro_batchs"])
                    if ga_steps <= 0:
                        raise ValueError(
                            f"one_optimizer_step_per_rollout requires positive num_micro_batchs, got {ga_steps}"
                        )
                else:
                    ga_steps = self.worker_config.training_args.gradient_accumulation_steps
                # TODO: support `keep_mini_batch`, The number of mini_batch may be smaller than original size
                dataloader = make_mini_batch_iter_for_dynamic_batching(
                    data=data,
                    epochs=self.pipeline_config.ppo_epochs,
                    ga_steps=ga_steps,
                )
            else:
                dataloader = data.make_iterator(
                    mini_batch_size=backward_batch_size,
                    epochs=self.pipeline_config.ppo_epochs,
                    seed=self.pipeline_config.seed,
                    dataloader_kwargs={"shuffle": True},
                )

            planned_steps = (
                self.pipeline_config.ppo_epochs
                if (one_step and self.worker_config.use_dynamic_batching_in_train)
                else data.batch.batch_size[0] * self.pipeline_config.ppo_epochs // backward_batch_size
            )
            actual_optimizer_steps = 0
            for batch_idx, backward_batch in tqdm(enumerate(dataloader),
                                                  desc=f"{self.worker_name} train global step {global_step}",
                                                  total=planned_steps):
                actual_optimizer_steps += 1
                pg_metrics = self._run_strategy_train_step(backward_batch)
                if self.worker_config.use_dynamic_batching_in_train or self.worker_config.use_sequence_packing:
                    pg_metrics = reduce_metrics(pg_metrics)
                append_to_dict(metrics, pg_metrics)

            metrics["actor/lr"] = self.strategy.scheduler.get_last_lr()[0]
            if one_step and self.worker_config.use_dynamic_batching_in_train:
                backward_steps = actual_optimizer_steps
            else:
                backward_steps = data.batch.batch_size[0] * self.pipeline_config.ppo_epochs // backward_batch_size
            metrics["actor/backward_steps"] = backward_steps

            # Divide @sum metrics by backward_steps to get average
            for key in list(metrics.keys()):
                if key.endswith("@sum"):
                    if isinstance(metrics[key], list):
                        total = flatten_sum(metrics[key])
                        metrics[key] = total / backward_steps if backward_steps > 0 else total
                    elif isinstance(metrics[key], (int, float)):
                        metrics[key] = metrics[key] / backward_steps if backward_steps > 0 else metrics[key]

            data.to("cpu")

        self._logprobs_cache.clear()
        output = DataProto(meta_info={"metrics": metrics})
        return output

    @register(dispatch_mode=Dispatch.DP_MP_COMPUTE, trace=True, prefetch=True, to_remote=True)
    def compute_log_probs(self, data: DataProto):
        """
        return DataProto.from_dict(tensors={'log_probs': output})
        """
        global_step = data.meta_info.get("global_step", 0)
        is_offload_states = data.meta_info.get("is_offload_states", True)
        metrics = {}
        with state_offload_manger(
            strategy=self.strategy,
            metrics=metrics,
            metric_infix=f"{self.cluster_name}/compute_log_probs",
            is_offload_states=is_offload_states,
            load_kwargs={"include": [OffloadStateType.model_params]},
        ):
            data = data.to(current_platform.device_type)
            data.meta_info["micro_batch_size"] = self.worker_config.infer_batch_size

            with torch.no_grad():
                results: Dict[str, torch.Tensor] = self.strategy.forward_step(
                    batch=data, forward_func=self.forward_func_log_probs
                )
            if results is None:
                return DataProto(batch=None, meta_info={"metrics": metrics})
            output = DataProto.from_dict(
                tensors={key: value for key, value in results.items() if torch.is_tensor(value)}
            )
            output = output.to("cpu")
            data.to("cpu")
            metrics.update(data.meta_info.pop('sequence_packing_metrics', {}))
        output.meta_info = {"metrics": metrics}
        return output

    def forward_func_log_probs(self, data: DataProto, output_tensor: torch.Tensor):
        """
        forward func 接口定义:
            data: DataProto, 由forward_step透传
            output_tensor: torch.Tensor, model.forward()的输出Tensor
        """
        log_probs = self.strategy.op_compute_log_probs(
            logits=output_tensor, input_ids=data.batch["input_ids"], attention_mask=data.batch["response_mask"]
        )
        entropy = self.strategy.op_compute_entropy(logits=output_tensor, attention_mask=data.batch["response_mask"])
        return torch.tensor(0., device=output_tensor.device), {"log_probs": log_probs.clone().detach(), "entropy": entropy.clone().detach()}

    def get_old_log_probs_with_cache(self, data: DataProto, log_probs: torch.Tensor) -> torch.Tensor:
        """
        Get old_log_probs with intra-step caching when enable_old_logprobs_recompute == False.
        When caching is enabled, the first forward pass log_probs can be reused as old_log_probs
        since they are mathematically equivalent in on-policy settings.
        This method can be overridden by subclasses for custom caching behavior.

        Args:
            data: DataProto containing input data and sample_uuids
            log_probs: Current forward pass log_probs tensor

        Returns:
            old_log_probs tensor (detached, no gradients)
        """
        # Original computation path when caching is disabled
        if self.pipeline_config.enable_old_logprobs_recompute or "sample_uuid" not in data.non_tensor_batch:
            # When enable_old_logprobs_recompute=True, use the pre-computed old_log_probs from batch
            return data.batch["old_log_probs"]

        sample_uuids = data.non_tensor_batch["sample_uuid"]

        # Check first sample_uuid for efficiency - if it exists, all likely exist
        first_uuid = sample_uuids[0]
        if first_uuid in self._logprobs_cache:
            # All samples likely cached, retrieve all from cache
            cached_old_log_probs = []

            for sample_uuid in sample_uuids:
                cached_old_log_probs.append(self._logprobs_cache[sample_uuid])

            old_log_probs = torch.cat(cached_old_log_probs, dim=0).to(current_platform.device_type)
        else:
            # Cache miss - use current log_probs as old_log_probs (mathematically equivalent in on-policy)
            old_log_probs = log_probs.detach()
            if self.pipeline_config.ppo_epochs > 1:
                for i, sample_uuid in enumerate(sample_uuids):
                    self._logprobs_cache[sample_uuid] = old_log_probs[i : i + 1].cpu()

        return old_log_probs

    def _run_strategy_train_step(self, backward_batch):
        """Run strategy.train_step with this worker's loss_func.

        Diffusion workers may override this to pass ``forward_and_backward``
        instead of ``loss_func`` for per-step backward.
        """
        return self.strategy.train_step(batch=backward_batch, loss_func=self.loss_func)

    def loss_func(self, data: DataProto, output_tensor: torch.Tensor):
        """
        loss func接口定义:
            data: DataProto, 由train_step透传
            output_tensor: torch.Tensor, model.forward()的输出Tensor
        """

        response_mask = data.batch["response_mask"][:, 1:].long()
        ref_log_probs = data.batch["ref_log_probs"]
        advantages = data.batch["advantages"]

        batch_num_tokens = data.meta_info['batch_num_tokens']
        global_valid_samples = data.meta_info['global_valid_samples']

        log_probs = self.strategy.op_compute_log_probs(
            logits=output_tensor, input_ids=data.batch["input_ids"], attention_mask=data.batch["response_mask"]
        )
        old_log_probs = self.get_old_log_probs_with_cache(data, log_probs)

        ratio = (log_probs - old_log_probs).exp()

        pg_clip_low = (
            self.pipeline_config.pg_clip_low
            if self.pipeline_config.use_pg_clip_range
            else self.pipeline_config.pg_clip
        )
        pg_clip_high = (
            self.pipeline_config.pg_clip_high
            if self.pipeline_config.use_pg_clip_range
            else self.pipeline_config.pg_clip
        )
        surr1 = ratio * advantages
        surr2 = ratio.clamp(1 - pg_clip_low, 1 + pg_clip_high) * advantages
        pg_loss = -torch.min(surr1, surr2)
        if self.pipeline_config.dual_clip_loss:
            dual_clip_loss = -torch.max(-pg_loss, (1 + self.pipeline_config.pg_clip * 2) * advantages)
            pg_loss = torch.where(advantages < 0, dual_clip_loss, pg_loss)

        pg_loss = agg_loss(loss_mat=pg_loss, loss_mask=response_mask, loss_agg_mode=self.pipeline_config.loss_agg_mode,
                           batch_num_tokens=batch_num_tokens['response_mask'],
                           global_valid_samples=global_valid_samples['response_mask'])

        kl_loss = compute_approx_kl(
            log_probs=log_probs, log_probs_base=ref_log_probs, action_mask=response_mask, kl_penalty="k3"
        )
        kl_loss = agg_loss(loss_mat=kl_loss, loss_mask=response_mask, loss_agg_mode=self.pipeline_config.loss_agg_mode,
                           batch_num_tokens=batch_num_tokens['response_mask'],
                           global_valid_samples=global_valid_samples['response_mask'])

        approxkl = compute_approx_kl(
            log_probs=log_probs, log_probs_base=old_log_probs, action_mask=response_mask, kl_penalty="mse"
        )
        policykl = compute_approx_kl(
            log_probs=log_probs, log_probs_base=old_log_probs, action_mask=response_mask, kl_penalty="kl"
        )
        clipped_low = (ratio < 1 - pg_clip_low).float()
        clipped_high = (ratio > 1 + pg_clip_high).float()
        clipped = (clipped_low + clipped_high).float()

        if self.pipeline_config.use_kl_loss:
            total_loss = pg_loss + kl_loss * self.pipeline_config.kl_loss_coef
        else:
            total_loss = pg_loss
        if self.pipeline_config.entropy_loss_coef > 0:
            entropy = self.strategy.op_compute_entropy(
                logits=output_tensor, attention_mask=data.batch["response_mask"]
            )
            entropy_loss = agg_loss(
                loss_mat=entropy,
                loss_mask=response_mask,
                loss_agg_mode=self.pipeline_config.loss_agg_mode,
                batch_num_tokens=batch_num_tokens['response_mask'],
                global_valid_samples=global_valid_samples['response_mask'],
            )
            total_loss = total_loss - entropy_loss * self.pipeline_config.entropy_loss_coef

        pg_metrics = {
            "actor/ppo_ratio_high_clipfrac": clipped_high.mean().detach().item(),
            "actor/ppo_ratio_low_clipfrac": clipped_low.mean().detach().item(),
            "actor/ppo_ratio_clipfrac": clipped.mean().detach().item(),
            "actor/ratio_mean": masked_mean(ratio, response_mask, dim=-1).mean().detach().item(),
            "actor/ratio_max": torch.max(ratio * response_mask).detach().item(),
            "actor/ratio_min": torch.min(ratio * response_mask + (1 - response_mask) * 1e10).detach().item(),
            "actor/clipfrac": agg_loss(
                loss_mat=torch.lt(surr2, surr1).float(),
                loss_mask=response_mask,
                loss_agg_mode=self.pipeline_config.loss_agg_mode,
                batch_num_tokens=batch_num_tokens['response_mask'],
                global_valid_samples=global_valid_samples['response_mask'],
            )
            .detach()
            .item(),
            "actor/pg_loss": pg_loss.detach().item(),
            "actor/kl_loss": kl_loss.detach().item(),
            "actor/total_loss": total_loss.detach().item(),
            "actor/approxkl": agg_loss(
                loss_mat=approxkl, loss_mask=response_mask, loss_agg_mode=self.pipeline_config.loss_agg_mode,
                batch_num_tokens=batch_num_tokens['response_mask'],
                global_valid_samples=global_valid_samples['response_mask'],
            )
            .detach()
            .item(),
            "actor/policykl": agg_loss(
                loss_mat=policykl, loss_mask=response_mask, loss_agg_mode=self.pipeline_config.loss_agg_mode,
                batch_num_tokens=batch_num_tokens['response_mask'],
                global_valid_samples=global_valid_samples['response_mask'],
            )
            .detach()
            .item(),
        }

        return total_loss, pg_metrics

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def do_checkpoint(self, global_step, is_last_step=None):
        if self.worker_config.offload_nccl:
            resume_nccl_communicators()
        with Timer("do_checkpoint") as total_timer:
            ckpt_id = f"checkpoint-{global_step}"

            # actor train是直接存在save dir目录下的，其他role是存在save_dir/cluster_name下的
            save_dir = os.path.join(self.pipeline_config.output_dir, self.worker_name, ckpt_id)
            self.logger.info(f"save checkpoint-{global_step} to {save_dir}")

            # could be passed for other strategy with kwargs
            exec_metrics: Dict = self.strategy.save_checkpoint(
                save_dir, global_step, ckpt_id, is_last_step=is_last_step
            )

        metrics = {
            f"time/{self.cluster_name}/do_checkpoint/total": total_timer.last,
        }
        metric_prefix = f"time/{self.cluster_name}/do_checkpoint"
        metrics.update({f"{metric_prefix}/{k}": v for k, v in exec_metrics.items()})
        output = DataProto(meta_info={"metrics": metrics})
        return output

    def _ensure_upload_tracking(self):
        lock = getattr(self, "_inflight_upload_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._inflight_upload_lock = lock
        if not hasattr(self, "_inflight_upload_steps"):
            self._inflight_upload_steps = {}
        if not hasattr(self, "_failed_upload_errors"):
            self._failed_upload_errors = {}
        return lock

    def track_upload_future(self, step: int, future) -> None:
        step = int(step)
        lock = self._ensure_upload_tracking()
        with lock:
            self._inflight_upload_steps.setdefault(step, []).append(future)

        def _prune(done_fut):
            exc = None
            try:
                exc = done_fut.exception()
            except BaseException as err:
                exc = err
            with lock:
                if exc is not None:
                    self._failed_upload_errors.setdefault(step, []).append(exc)
                futs = self._inflight_upload_steps.get(step)
                if not futs:
                    return
                remaining = [f for f in futs if not f.done()]
                if remaining:
                    self._inflight_upload_steps[step] = remaining
                else:
                    self._inflight_upload_steps.pop(step, None)

        if hasattr(future, "add_done_callback"):
            future.add_done_callback(_prune)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, clear_cache=False)
    def wait_for_upload(self, step: int) -> None:
        step = int(step)
        lock = self._ensure_upload_tracking()
        errors: List[BaseException] = []
        while True:
            with lock:
                pending = list(self._inflight_upload_steps.get(step) or [])
                if not pending:
                    recorded = list(self._failed_upload_errors.get(step) or [])
                    break
            for fut in pending:
                try:
                    fut.result()
                except BaseException as exc:
                    errors.append(exc)
            with lock:
                cur = self._inflight_upload_steps.get(step)
                if cur:
                    remaining = [f for f in cur if not f.done()]
                    if remaining:
                        self._inflight_upload_steps[step] = remaining
                    else:
                        self._inflight_upload_steps.pop(step, None)
        with lock:
            if errors:
                existing = self._failed_upload_errors.setdefault(step, [])
                for err in errors:
                    if err not in existing:
                        existing.append(err)
            all_errors = list(self._failed_upload_errors.get(step) or recorded)
        if all_errors:
            raise RuntimeError(
                f"async upload failed for checkpoint-{step}: {all_errors[0]}"
            ) from all_errors[0]

    def _active_inflight_upload_steps(self) -> set:
        inflight = getattr(self, "_inflight_upload_steps", None)
        if not inflight:
            return set()
        if not isinstance(inflight, dict):
            return {int(s) for s in inflight}
        lock = getattr(self, "_inflight_upload_lock", None)
        active = set()
        ctx = lock if lock is not None else threading.Lock()
        with ctx:
            for step in list(inflight.keys()):
                remaining = [f for f in inflight[step] if not f.done()]
                if remaining:
                    inflight[step] = remaining
                    active.add(int(step))
                else:
                    inflight.pop(step, None)
        return active

    def _is_node_local_rank_zero(self) -> bool:
        env_val = os.environ.get("ROLL_NODE_LOCAL_RANK")
        if env_val is not None and env_val != "":
            return int(env_val) == 0
        rank_info = getattr(self, "rank_info", None)
        if rank_info is not None and getattr(rank_info, "rank", None) is not None:
            gpus_per_node = max(1, int(getattr(self.pipeline_config, "num_gpus_per_node", 1) or 1))
            return int(rank_info.rank) % gpus_per_node == 0
        return getattr(self, "local_rank", 0) == 0

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, clear_cache=False)
    def get_inflight_upload_steps(self) -> List[int]:
        return sorted(self._active_inflight_upload_steps())

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, clear_cache=False)
    def mark_hf_published(self, ckpt_id: str) -> Optional[str]:
        if not self._is_node_local_rank_zero():
            return None
        ckpt_root = (getattr(self.pipeline_config, "checkpoint_config", None) or {}).get("output_dir")
        if not ckpt_root:
            ckpt_root = self.pipeline_config.output_dir
        marker_path = os.path.join(ckpt_root, ckpt_id, _HF_PUBLISHED_MARKER)
        _atomic_write_json(
            marker_path,
            {
                "ckpt_id": ckpt_id,
                "node_rank": int(os.environ.get("NODE_RANK", 0)),
                "published_at": time.time(),
            },
        )
        return marker_path

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, clear_cache=False)
    def cleanup_old_checkpoints(self, steps_to_delete: List[int]) -> Dict[str, List[int]]:
        if not getattr(self.pipeline_config, "cleanup_checkpoint_root", False):
            return {"deleted": [], "skipped": list(steps_to_delete)}
        if not self._is_node_local_rank_zero():
            return {"deleted": [], "skipped": []}
        inflight = self._active_inflight_upload_steps()
        ckpt_root = (getattr(self.pipeline_config, "checkpoint_config", None) or {}).get("output_dir")
        output_dir = getattr(self.pipeline_config, "output_dir", None)
        is_hf_only = _is_hf_only_config(self.pipeline_config, self.worker_config)
        deleted: List[int] = []
        skipped: List[int] = []
        for raw_step in steps_to_delete:
            step = int(raw_step)
            ckpt_name = f"checkpoint-{step}"
            if step in inflight:
                skipped.append(step)
                continue
            candidate_dirs: List[str] = []
            if ckpt_root:
                root_ckpt = os.path.join(ckpt_root, ckpt_name)
                if os.path.exists(root_ckpt):
                    candidate_dirs.append(root_ckpt)
            if output_dir and os.path.isdir(output_dir):
                for subdir in os.listdir(output_dir):
                    subdir_path = os.path.join(output_dir, subdir)
                    if not os.path.isdir(subdir_path):
                        continue
                    ckpt_dir = os.path.join(subdir_path, ckpt_name)
                    if os.path.exists(ckpt_dir):
                        candidate_dirs.append(ckpt_dir)
            if not candidate_dirs:
                continue
            if _is_checkpoint_pinned(step, candidate_dirs):
                skipped.append(step)
                continue
            if is_hf_only and ckpt_root:
                marker_path = os.path.join(ckpt_root, ckpt_name, _HF_PUBLISHED_MARKER)
                if not os.path.isfile(marker_path):
                    skipped.append(step)
                    continue
            removed_any = False
            failed = False
            for ckpt_dir in candidate_dirs:
                try:
                    shutil.rmtree(ckpt_dir)
                    removed_any = True
                    self.logger.info(f"Deleted old checkpoint: {ckpt_dir}")
                except Exception as exc:
                    failed = True
                    self.logger.warning(f"Failed to delete checkpoint {ckpt_dir}: {exc}")
            if failed:
                skipped.append(step)
            elif removed_any:
                deleted.append(step)
        return {"deleted": deleted, "skipped": skipped}


class InferWorker(Worker):
    def __init__(self, worker_config: WorkerConfig):
        super().__init__(worker_config=worker_config)
        self.tokenizer = None
        self.strategy = None

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    async def initialize(self, pipeline_config):
        super().initialize(pipeline_config)

        self.strategy = create_strategy(worker=self)

        await self.strategy.initialize(model_provider=default_actor_model_provider)
        self.tokenizer = getattr(self.strategy, "tokenizer")
        self.logger.info(f"{self.worker_name} initialized")

        await self.strategy.offload_states()

        # Platform must have been initialized when calling current_platform.reset_max_memory_allocated
        # with arguments (inside state_offload_manager). We explicitly init platform here because
        # current process is used as engine client when using vllm v1 engine, and
        # there is no chance to init platform context.
        current_platform.init()

    def get_url(self):
        return self.strategy.get_url()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    async def load_states(self, *args, **kwargs):
        await self.strategy.load_states(*args, **kwargs)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    async def offload_states(self, *args, **kwargs):
        await self.strategy.offload_states(*args, **kwargs)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    async def load_states_partial(self, target_dp_ranks: List[int]):
        """Load states for workers whose dp_rank is in target_dp_ranks."""

        # Log entry memory (only for TP rank 0 to reduce log spam)
        if self.rank_info.tp_rank == 0:
            log_gpu_memory_usage(
                head=f"Worker {self.rank} (DP {self.rank_info.dp_rank}) load_states_partial_entry",
                logger=self.logger,
                rank=None
            )

        assert getattr(self, "strategy", None) is not None, "worker has no strategy to load"
        if self.rank_info.dp_rank in target_dp_ranks:
            # AST: AST_PRECONDITION(is_model_in_gpu is False) - verify strategy offloaded before load
            is_loaded = self.strategy.is_model_in_gpu()

            assert is_loaded is False, (
                    f"Pre-condition: strategy must be offloaded before load_states_partial, "
                    f"got Worker {self.rank} (DP {self.rank_info.dp_rank}) is_model_in_gpu={is_loaded}"
                )

            await self.strategy.load_states()
            self.logger.info(f"Worker {self.rank} (DP {self.rank_info.dp_rank}) loaded states")
        else:
            self.logger.debug(f"Worker {self.rank} (DP {self.rank_info.dp_rank}) skipped load")


        # Log exit memory (only for TP rank 0 to reduce log spam)
        if self.rank_info.tp_rank == 0:
            log_gpu_memory_usage(
                head=f"Worker {self.rank} (DP {self.rank_info.dp_rank}) load_states_partial_exit",
                logger=self.logger,
                rank=None
            )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    async def offload_states_partial(self, target_dp_ranks: List[int]):
        """Offload states for workers whose dp_rank is in target_dp_ranks."""

        # Log entry memory (only for TP rank 0 to reduce log spam)
        if self.rank_info.tp_rank == 0:
            log_gpu_memory_usage(
                head=f"Worker {self.rank} (DP {self.rank_info.dp_rank}) offload_states_partial_entry",
                logger=self.logger,
                rank=None
            )

        assert getattr(self, "strategy", None) is not None, "worker has no strategy to offload"
        if self.rank_info.dp_rank in target_dp_ranks:
            # AST: AST_PRECONDITION(is_model_in_gpu is True) - verify strategy loaded before offload
            is_loaded = self.strategy.is_model_in_gpu

            assert is_loaded is True, (
                    f"Pre-condition: strategy must be loaded before offload_states_partial, "
                    f"got Worker {self.rank} (DP {self.rank_info.dp_rank}) is_model_in_gpu={is_loaded}"
                )

            await self.strategy.offload_states()
            self.logger.info(f"Worker {self.rank} (DP {self.rank_info.dp_rank}) offloaded states")
        else:
            self.logger.debug(f"Worker {self.rank} (DP {self.rank_info.dp_rank}) skipped offload")


        # Log exit memory and verify offload success (only for TP rank 0 to reduce log spam)
        if self.rank_info.tp_rank == 0:
            log_gpu_memory_usage(
                head=f"Worker {self.rank} (DP {self.rank_info.dp_rank}) offload_states_partial_exit",
                logger=self.logger,
                rank=None
            )

            # Verify offloaded workers have near-zero GPU memory usage
            if self.rank_info.dp_rank in target_dp_ranks:
                import torch
                gpu_memory_gb = torch.cuda.memory_allocated() / 1024**3
                if gpu_memory_gb > 1.0:
                    raise RuntimeError(
                        f"GPU memory not properly offloaded for Worker {self.rank} (DP {self.rank_info.dp_rank}): "
                        f"{gpu_memory_gb:.2f} GB still allocated (expected < 1 GB after offload)"
                    )


    async def broadcast_parameter(self, *args, **kwargs):
        await self.strategy.broadcast_parameter(*args, **kwargs)

    async def setup_collective_group(self, *args, **kwargs):
        await self.strategy.setup_collective_group(*args, **kwargs)

    async def start_model_update(self, *args, **kwargs):
        raise NotImplementedError

    async def update_parameter_in_bucket(self, *args, **kwargs):
        await self.strategy.update_parameter_in_bucket(*args, **kwargs)

    async def add_lora(self, *args, **kwargs):
        return await self.strategy.add_lora(*args, **kwargs)

    async def set_ema_decay(self, ema_decay: float):
        if hasattr(self.strategy, "set_ema_decay"):
            await self.strategy.set_ema_decay(ema_decay)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    async def set_global_steps(self, global_step: int):
        if hasattr(self.strategy, "set_global_steps"):
            await self.strategy.set_global_steps(global_step)

    @register(dispatch_mode=Dispatch.DP_MP_COMPUTE)
    async def generate(self, data: DataProto):
        """
        batch = TensorDict(
            {
                'prompts': idx,
                'responses': response,
                'input_ids': seq,  # here input_ids become the whole sentences
                'attention_mask': attention_mask,
                'position_ids': position_ids,
                'old_log_probs': log_probs,
            },
            batch_size=batch_size)
        return DataProto(batch=batch)
        """
        if "generation_config" not in data.meta_info:
            generation_config = self.worker_config.generating_args.to_dict()
        else:
            generation_config = data.meta_info["generation_config"]

        generation_config["eos_token_id"] = [self.tokenizer.eos_token_id, self.tokenizer.pad_token_id]
        generation_config["pad_token_id"] = self.tokenizer.pad_token_id

        global_step = data.meta_info.get("global_step", 0)
        self.logger.info(f"{self.worker_name} generate global step {global_step}")

        data = data.to("cuda")
        data.meta_info["micro_batch_size"] = self.worker_config.infer_batch_size

        output = await self.strategy.generate(batch=data, generation_config=generation_config)
        output = postprocess_generate(
            prompts=data,
            output=output,
            num_return_sequences=generation_config["num_return_sequences"],
            sequence_length=self.pipeline_config.sequence_length,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        data.to("cpu")
        output = output.to("cpu")
        return output

    async def generate_request(self, payload: Dict) -> Dict:
        """
        payload: {
            input_ids": list[int],
            Optinal(multi_modal_data): dict[prompt_token_ids: list[int], multi_modal_data: dict[iamge, ...]],
            rid: str,
            sampling_params: dict,
            Optional(**strategy_specific_fields), # e.g. return_logprob for sglang
        }
        """
        return await self.strategy.generate_request(payload=payload)

    async def abort_requests(self, request_ids):
        await self.strategy.abort_requests(request_ids)
    
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    async def process_weights_after_loading(self):
        if getattr(self, "strategy", None) is not None:
            await self.strategy.process_weights_after_loading()


class CriticWorker(Worker):

    def __init__(self, worker_config: WorkerConfig):
        super().__init__(worker_config=worker_config)
        self.tokenizer = None
        self.strategy: Optional[Union[InferenceStrategy, TrainStrategy]] = None

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def initialize(self, pipeline_config):
        super().initialize(pipeline_config)

        self.strategy = create_strategy(worker=self)

        self.strategy.initialize(model_provider=default_value_model_provider)
        self.tokenizer = self.strategy.tokenizer

        if self.pipeline_config.resume_from_checkpoint or self.pipeline_config.auto_resume:
            ckpt_uri = None
            if self.pipeline_config.auto_resume or self.pipeline_config.resume_from_checkpoint is True:
                ckpt_uri = get_latest_ckpt(self.pipeline_config.checkpoint_config)
            if ckpt_uri is None and isinstance(self.pipeline_config.resume_from_checkpoint, str):
                ckpt_uri = self.pipeline_config.resume_from_checkpoint
            if ckpt_uri:
                load_dir = os.path.join(download_model(ckpt_uri), self.cluster_name)
                self.strategy.load_checkpoint(load_dir=load_dir, tag="checkpoint")

        self.logger.info(f"{self.worker_name} initialized")

        self.strategy.offload_states()

    @register(dispatch_mode=Dispatch.DP_MP_COMPUTE, trace=True, prefetch=True, to_remote=True)
    def compute_values(self, data: DataProto):
        """
        return DataProto.from_dict(tensors={'values': values})
        """
        global_step = data.meta_info.get("global_step", 0)
        is_offload_states = data.meta_info.get("is_offload_states", True)
        metrics = {}
        with state_offload_manger(
            strategy=self.strategy,
            metrics=metrics,
            metric_infix=f"{self.cluster_name}/compute_values",
            is_offload_states=is_offload_states,
            load_kwargs={"include": [OffloadStateType.model_params]},
        ):
            data = data.to(current_platform.device_type)
            data.meta_info["micro_batch_size"] = self.worker_config.infer_batch_size
            with torch.no_grad():
                results: Dict[str, torch.Tensor] = self.strategy.forward_step(
                    batch=data, forward_func=self.forward_func_values
                )

            output = DataProto.from_dict(tensors={"values": results["values"]})
            data.to("cpu")
            output = output.to("cpu")
            metrics.update(data.meta_info.pop('sequence_packing_metrics', {}))

        output.meta_info = {"metrics": metrics}
        return output

    @register(dispatch_mode=Dispatch.DP_MP_COMPUTE, trace=True, prefetch=True, to_remote=False)
    def train_step(self, data: DataProto):
        """
        return DataProto(meta_info={'metrics': metrics})
        """
        global_step = data.meta_info.get("global_step", 0)
        is_offload_states = data.meta_info.get("is_offload_states", True)
        metrics = {}
        with state_offload_manger(
            strategy=self.strategy,
            metrics=metrics,
            metric_infix=f"{self.cluster_name}/train_step",
            is_offload_states=is_offload_states,
            load_kwargs={"include": [OffloadStateType.model_params, OffloadStateType.other_params]},
        ):
            data = data.to(current_platform.device_type)
            per_device_train_batch_size = self.worker_config.training_args.per_device_train_batch_size
            backward_batch_size = (
                per_device_train_batch_size * self.worker_config.training_args.gradient_accumulation_steps
            )

            dataloader = data.make_iterator(
                mini_batch_size=backward_batch_size,
                epochs=getattr(self.pipeline_config, "critic_epochs", 1),
                seed=self.pipeline_config.seed,
                dataloader_kwargs={"shuffle": True},
            )

            for batch_idx, data in tqdm(
                enumerate(dataloader),
                desc=f"{self.worker_name} train global step {global_step}",
                total=data.batch.batch_size[0] * getattr(self.pipeline_config, "critic_epochs", 1) // backward_batch_size,
            ):
                vf_metrics = self.strategy.train_step(batch=data, loss_func=self.loss_func)
                append_to_dict(metrics, vf_metrics)

            data.to("cpu")
            metrics["critic/lr"] = self.strategy.scheduler.get_last_lr()[0]

        output = DataProto(meta_info={"metrics": metrics}).to("cpu")

        return output

    def loss_func(self, data: DataProto, output_tensor: torch.Tensor):
        """
        loss func接口定义:
            data: DataProto, 由train_step透传
            output_tensor: torch.Tensor, model.forward()的输出Tensor
        """
        response_mask = data.batch["response_mask"][:, 1:]
        old_values = data.batch["values"]
        returns = data.batch["returns"]

        values, _ = self.forward_func_values(data=data, output_tensor=output_tensor)

        if self.pipeline_config.value_clip is not None:
            values_clipped = torch.clip(
                values,
                old_values - self.pipeline_config.value_clip,
                old_values + self.pipeline_config.value_clip,
            )
            surr1 = (values - returns) ** 2
            surr2 = (values_clipped - returns) ** 2
            vf_clipfrac = masked_mean(torch.gt(surr2, surr1).float(), response_mask, dim=-1).mean()
            loss = torch.max(surr1, surr2)
        else:
            loss = (values - returns) ** 2
            vf_clipfrac = masked_mean(loss, response_mask, dim=-1).mean()

        vf_loss = 0.5 * masked_mean(loss, response_mask, dim=-1).mean()

        vf_metrics = {
            "critic/loss": vf_loss.detach().item(),
            "critic/value": (masked_mean(old_values, response_mask, dim=-1)).mean().detach().item(),
            "critic/vpred": (masked_mean(values, response_mask, dim=-1)).mean().detach().item(),
            "critic/clipfrac": vf_clipfrac.detach().item(),
            "critic/error": masked_mean((values - returns) ** 2, response_mask, dim=-1).mean().detach().item(),
        }

        return vf_loss, vf_metrics

    def forward_func_values(self, data: DataProto, output_tensor: torch.Tensor):
        values = output_tensor[:, :-1]
        values = values.squeeze(dim=-1)
        return values, {"values": values.clone().detach()}

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def do_checkpoint(self, global_step, is_last_step=None):
        with Timer("do_checkpoint") as total_timer:
            ckpt_id = f"checkpoint-{global_step}"
            save_dir = os.path.join(self.pipeline_config.output_dir, self.worker_name, ckpt_id, self.cluster_name)
            critic_save_dir = os.path.join(self.pipeline_config.output_dir, self.worker_name, ckpt_id)
            self.logger.info(f"save checkpoint-{global_step} to {save_dir}")
            exec_metrics: Dict = self.strategy.save_checkpoint(
                save_dir, global_step, ckpt_id, local_state_path=critic_save_dir, is_last_step=is_last_step
            )

        metrics = {
            f"time/{self.cluster_name}/do_checkpoint/total": total_timer.last,
        }
        metric_prefix = f"time/{self.cluster_name}/do_checkpoint"
        metrics.update({f"{metric_prefix}/{k}": v for k, v in exec_metrics.items()})
        output = DataProto(meta_info={"metrics": metrics})
        return output


class RewardWorker(Worker):
    """
    Reward Model 使用 AutoModelForSequenceClassification 协议
    """

    def __init__(self, worker_config: WorkerConfig):
        super().__init__(worker_config=worker_config)
        self.tokenizer = None
        self.strategy: Optional[Union[InferenceStrategy, TrainStrategy]] = None

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def initialize(self, pipeline_config):
        super().initialize(pipeline_config)

        self.strategy = create_strategy(worker=self)

        self.strategy.initialize(model_provider=default_reward_model_provider)
        self.tokenizer = self.strategy.tokenizer

        self.logger.info(f"{self.worker_name} initialized")
        self.strategy.offload_states()

    @register(dispatch_mode=Dispatch.DP_MP_COMPUTE, clear_cache=False)
    def compute_rewards(self, data: DataProto):
        """
        return DataProto.from_dict(tensors={'rewards': rewards})
        """
        global_step = data.meta_info.get("global_step", 0)
        is_offload_states = data.meta_info.get("is_offload_states", True)
        metrics = {}
        with state_offload_manger(
            strategy=self.strategy,
            metrics=metrics,
            metric_infix=f"{self.cluster_name}/compute_rewards",
            is_offload_states=is_offload_states,
        ):
            data = data.to(current_platform.device_type)

            # TODO: _switch_chat_template, 异构reward model

            data.meta_info["micro_batch_size"] = self.worker_config.infer_batch_size
            with torch.no_grad():
                results: Dict[str, torch.Tensor] = self.strategy.forward_step(
                    batch=data, forward_func=self.forward_func_values
                )
            token_level_rewards = results["values"]  # (bsz, input_ids.shape[1]-1)
            input_ids = data.batch["input_ids"][:, 1:]
            seq_lengths = torch.eq(input_ids, self.tokenizer.pad_token_id).int().argmax(-1) - 1
            seq_lengths = (seq_lengths % input_ids.shape[-1]).to(token_level_rewards.device)
            response_level_rewards = token_level_rewards[
                torch.arange(seq_lengths.shape[0], device=token_level_rewards.device), seq_lengths
            ]

            output = DataProto.from_dict(
                tensors={"token_level_rewards": token_level_rewards, "response_level_rewards": response_level_rewards}
            )

            data.to("cpu")
            output = output.to("cpu")
            metrics.update(data.meta_info.pop('sequence_packing_metrics', {}))

        output.meta_info = {"metrics": metrics}
        return output

    def forward_func_values(self, data: DataProto, output_tensor: torch.Tensor):
        values = output_tensor[:, 1:]
        values = values.squeeze(dim=-1)
        return values, {"values": values.clone().detach()}
