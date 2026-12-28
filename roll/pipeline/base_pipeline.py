import json
import math
import os
import re
import shutil
import time
from collections import defaultdict
from concurrent import futures
from typing import Any, Dict, List

import ray
from ray.util.placement_group import PlacementGroup
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from transformers import set_seed

from roll.distributed.executor.cluster import Cluster
from roll.distributed.executor.model_update_group import ModelUpdateGroup
from roll.distributed.scheduler.protocol import DataProto
from roll.distributed.scheduler.resource_manager import ResourceManager
from roll.distributed.scheduler.transfer_backend import init_transfer_backend
from roll.utils.checkpoint_manager import CheckpointManager, download_model, get_latest_ckpt
from roll.utils.functionals import reduce_metrics
from roll.utils.import_utils import safe_import_class
from roll.utils.logging import get_logger
from roll.utils.telemetry import init_telemetry, shutdown_telemetry, start_otel_collector
from roll.utils.tracking import create_tracker, inject_gpu_type_info
from roll.utils.worker_state import WorkerState

logger = get_logger()

_HF_PUBLISHED_MARKER = ".rise_hf_published.json"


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


def _is_checkpoint_pinned(step: int, ckpt_dirs: List[str], work_root: str = None) -> bool:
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


class BasePipeline:
    model_update_groups: List[ModelUpdateGroup] = []
    checkpoint_clusters: List = []

    def __init__(self, pipeline_config):
        set_seed(seed=pipeline_config.seed)
        self.pipeline_config = pipeline_config
        self.resource_manager = ResourceManager(
            num_nodes=self.pipeline_config.num_nodes,
            num_gpus_per_node=self.pipeline_config.num_gpus_per_node,
            strict_node_placement=getattr(self.pipeline_config, "strict_node_placement", False),
        )
        self.state = WorkerState()
        self.checkpoint_manager = CheckpointManager(checkpoint_config=self.pipeline_config.checkpoint_config, register=True)
        self.tracker_config = self.pipeline_config.to_dict()
        self.tracker_kwargs = dict(self.pipeline_config.tracker_kwargs)
        if os.environ.get("ROLL_TAG_GPU_TYPE", "0") == "1":
            inject_gpu_type_info(self.tracker_kwargs, self.tracker_config, self.pipeline_config.exp_name)
        self.tracker = create_tracker(
            tracker_name=self.pipeline_config.track_with,
            config=self.tracker_config,
            **self.tracker_kwargs,
        )

        # Initialize OpenTelemetry tracing on driver if enabled
        if os.environ.get("ROLL_OTEL_ENABLED") == "1":
            otlp_endpoint = os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"]
            start_otel_collector(
                endpoint=otlp_endpoint,
                output_dir=self.pipeline_config.otlp_output_dir,
            )
            init_telemetry(
                service_name="driver",
                otlp_endpoint=otlp_endpoint,
            )

        init_transfer_backend(pipeline_config.transfer_backend)

        self.resume_from_checkpoint = False
        self.executor: futures.ThreadPoolExecutor = futures.ThreadPoolExecutor(max_workers=5)
        self.resume_futures = []
        self._inflight_upload_steps: Dict[int, List[futures.Future]] = {}

        if self.pipeline_config.resume_from_checkpoint or self.pipeline_config.auto_resume:
            ckpt_uri = None
            if self.pipeline_config.auto_resume or self.pipeline_config.resume_from_checkpoint is True:
                ckpt_uri = get_latest_ckpt(self.pipeline_config.checkpoint_config)
            if ckpt_uri is None and isinstance(self.pipeline_config.resume_from_checkpoint, str):
                ckpt_uri = self.pipeline_config.resume_from_checkpoint
            if ckpt_uri:
                self.resume_from_checkpoint = download_model(ckpt_uri)
            else:
                self.resume_from_checkpoint = False

        if self.resume_from_checkpoint:
            logger.info(f"resume_from_checkpoint: {self.resume_from_checkpoint}")
            load_dir = os.path.join(self.resume_from_checkpoint, "pipeline")
            loaded_state = WorkerState.load_from_json(load_dir=load_dir, tag="pipeline")
            if getattr(self.pipeline_config, "resume_weights_only_hf", False):
                self.state.step = loaded_state.step
                self.state.log_history = loaded_state.log_history
            else:
                self.state = loaded_state

            def resume_metrics():
                for metrics in self.state.log_history:
                    self.tracker.log(values=metrics, step=metrics["system/step"])

            self.resume_futures.append(self.executor.submit(resume_metrics))

    def create_clusters_parallel(self, cluster_specs: List[tuple]) -> Dict[str, Cluster]:
        """Create all clusters in parallel via ThreadPoolExecutor.

        Args:
            cluster_specs: List of (label, name, worker_cls, worker_config) tuples.

        Returns:
            Dict mapping label to created Cluster instance.
        """
        num_clusters = len(cluster_specs)

        # Pre-import all worker classes sequentially in the main thread to avoid
        # concurrent importlib.import_module() deadlocks when modules have cross
        # dependencies (e.g. rewards/__init__.py imports from multiple submodules).
        # After pre-import, worker_cls is resolved to an actual class object,
        # so Cluster.__init__ skips the safe_import_class() call entirely.
        resolved_specs = []
        for label, name, worker_cls, worker_config in cluster_specs:
            if isinstance(worker_cls, str):
                worker_cls = safe_import_class(worker_cls)
                assert worker_cls is not None, (
                    f"Failed to pre-import worker class for cluster '{label}' ({name})"
                )
            resolved_specs.append((label, name, worker_cls, worker_config))

        with futures.ThreadPoolExecutor(max_workers=num_clusters) as executor:
            future_to_label = {
                executor.submit(
                    Cluster,
                    name=name,
                    worker_cls=worker_cls,
                    resource_manager=self.resource_manager,
                    worker_config=worker_config,
                ): label
                for label, name, worker_cls, worker_config in resolved_specs
            }
            results: Dict[str, Cluster] = {}
            for future in futures.as_completed(future_to_label):
                label = future_to_label[future]
                results[label] = future.result()
        return results

    def run(self):
        pass

    def set_model_update_pair(self, src_cluster, tgt_cluster, frequency=1):
        self.model_update_groups.append(
            ModelUpdateGroup(src_cluster=src_cluster, tgt_cluster=tgt_cluster, frequency=frequency, pipeline_config=self.pipeline_config)
        )

    def set_checkpoint_clusters(self, *clusters):
        self.checkpoint_clusters.extend(clusters)

    def model_update(self, global_step):
        metrics = {}
        for model_update_group in self.model_update_groups:
            metrics.update(model_update_group.model_update(global_step))
            model_update_group.tgt_cluster.process_weights_after_loading()
        return metrics

    def _is_hf_only_checkpoint(self) -> bool:
        actor_train = getattr(self, "actor_train", None)
        worker_cfg = getattr(actor_train, "worker_config", None) if actor_train is not None else None
        if worker_cfg is None:
            worker_cfg = getattr(self.pipeline_config, "actor_train", None)
        if worker_cfg is None:
            return False
        training_args = getattr(worker_cfg, "training_args", None)
        strategy_args = getattr(worker_cfg, "strategy_args", None)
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

    def _active_inflight_upload_steps(self) -> set:
        active = set()
        inflight = getattr(self, "_inflight_upload_steps", None)
        if isinstance(inflight, dict):
            for step in list(inflight.keys()):
                remaining = [f for f in inflight[step] if not f.done()]
                if remaining:
                    inflight[step] = remaining
                    active.add(int(step))
                else:
                    inflight.pop(step, None)
        elif inflight:
            active.update(int(s) for s in inflight)
        actor_train = getattr(self, "actor_train", None)
        if actor_train is not None and hasattr(actor_train, "get_inflight_upload_steps"):
            for worker_steps in actor_train.get_inflight_upload_steps() or []:
                active.update(int(s) for s in (worker_steps or []))
        return active

    def do_checkpoint(self, global_step, is_last_step=None):
        if is_last_step is None:
            is_last_step = global_step == self.pipeline_config.max_steps - 1

        metrics = self.state.log_history[-1]
        metrics["system/step"] = global_step
        should_save = self.pipeline_config.save_steps > 0 and (
            (global_step == 0 and self.pipeline_config.max_steps == 1)
            or (
                global_step > 0
                and (
                    global_step % self.pipeline_config.save_steps == 0
                    or global_step == self.pipeline_config.max_steps - 1
                )
            )
        )
        if should_save:
            total_workers = sum(cluster.world_size for cluster in self.checkpoint_clusters)
            self.checkpoint_manager.init_register_counter(total_workers+1) # 1 means pipeline state

            ckpt_metrics_refss = []
            for cluster in self.checkpoint_clusters:
                ckpt_metrics_refss.append(
                    cluster.do_checkpoint(global_step=global_step, is_last_step=is_last_step, blocking=False)
                )

            for ckpt_metrics_refs in ckpt_metrics_refss:
                # A full distributed optimizer save can take longer than the
                # ordinary rollout/RPC deadline.  Checkpoint completion has
                # its own optional deadline and defaults to waiting for the
                # workers instead of killing a valid, still-writing save.
                ckpt_metrics = DataProto.materialize_concat(
                    data_refs=ckpt_metrics_refs,
                    timeout=getattr(self.pipeline_config, "checkpoint_rpc_timeout", None),
                )
                metrics.update(reduce_metrics(ckpt_metrics.meta_info.pop("metrics", {})))

            ckpt_id = f"checkpoint-{global_step}"
            pipeline_save_dir = os.path.join(self.pipeline_config.output_dir, "pipeline", ckpt_id)
            save_dir = os.path.join(self.pipeline_config.output_dir, "pipeline", ckpt_id, "pipeline")
            self.state.save_to_json(save_dir=save_dir, tag="pipeline")
            self.state.save_rng_state(save_dir=save_dir, tag="pipeline")
            is_hf_only = self._is_hf_only_checkpoint()
            
            if self.pipeline_config.checkpoint_config.get("async_upload", True) and not is_last_step:
                fut = self.executor.submit(self.checkpoint_manager.upload, ckpt_id=ckpt_id, local_state_path=pipeline_save_dir)
                if fut is not None and isinstance(getattr(self, "_inflight_upload_steps", None), dict):
                    self._inflight_upload_steps.setdefault(int(global_step), []).append(fut)
                if is_hf_only and hasattr(fut, "result"):
                    fut.result()
            else:
                self.checkpoint_manager.upload(ckpt_id=ckpt_id, local_state_path=pipeline_save_dir)

            if is_hf_only:
                actor_train = getattr(self, "actor_train", None)
                if actor_train is not None and hasattr(actor_train, "wait_for_upload"):
                    actor_train.wait_for_upload(global_step)
                if actor_train is not None and hasattr(actor_train, "mark_hf_published"):
                    actor_train.mark_hf_published(ckpt_id=ckpt_id)

            # Clean up old checkpoints if max_ckpt_to_keep is set
            self._cleanup_old_checkpoints()

        futures.wait(self.resume_futures)
        self.resume_futures.clear()

    def _cleanup_old_checkpoints(self):
        """Remove old checkpoints if max_ckpt_to_keep is set."""
        max_ckpt = getattr(self.pipeline_config, 'max_ckpt_to_keep', 0)
        if max_ckpt <= 0:
            return

        cleanup_root = bool(getattr(self.pipeline_config, "cleanup_checkpoint_root", False))
        output_dir = self.pipeline_config.output_dir
        ckpt_root = (getattr(self.pipeline_config, "checkpoint_config", None) or {}).get("output_dir") if cleanup_root else None
        if not os.path.exists(output_dir) and not (ckpt_root and os.path.exists(ckpt_root)):
            return

        # Pattern to match checkpoint directories: checkpoint-{step}
        ckpt_pattern = re.compile(r'^checkpoint-(\d+)$')

        # Collect all checkpoint steps across all subdirectories (and checkpoint root when enabled)
        all_ckpt_steps = set()
        if os.path.exists(output_dir):
            for subdir in os.listdir(output_dir):
                subdir_path = os.path.join(output_dir, subdir)
                if not os.path.isdir(subdir_path):
                    continue
                for item in os.listdir(subdir_path):
                    match = ckpt_pattern.match(item)
                    if match:
                        all_ckpt_steps.add(int(match.group(1)))
        if ckpt_root and os.path.isdir(ckpt_root):
            for item in os.listdir(ckpt_root):
                match = ckpt_pattern.match(item)
                if match:
                    all_ckpt_steps.add(int(match.group(1)))

        # Sort steps and determine which to delete
        sorted_steps = sorted(all_ckpt_steps, reverse=True)
        steps_to_delete = sorted_steps[max_ckpt:]

        if not steps_to_delete:
            return

        if not cleanup_root:
            logger.info(f"Cleaning up old checkpoints. Keeping {max_ckpt}, deleting steps: {steps_to_delete}")
            for subdir in os.listdir(output_dir):
                subdir_path = os.path.join(output_dir, subdir)
                if not os.path.isdir(subdir_path):
                    continue
                for step in steps_to_delete:
                    ckpt_dir = os.path.join(subdir_path, f"checkpoint-{step}")
                    if os.path.exists(ckpt_dir):
                        try:
                            shutil.rmtree(ckpt_dir)
                            logger.info(f"Deleted old checkpoint: {ckpt_dir}")
                        except Exception as e:
                            logger.warning(f"Failed to delete checkpoint {ckpt_dir}: {e}")
            return

        inflight_steps = self._active_inflight_upload_steps()
        is_hf_only = self._is_hf_only_checkpoint()
        eligible_for_workers: List[int] = []
        driver_deletable: Dict[int, List[str]] = {}

        for step in steps_to_delete:
            if step in inflight_steps:
                logger.info(f"Skipping cleanup for checkpoint-{step}: upload still in flight")
                continue
            ckpt_name = f"checkpoint-{step}"
            candidate_dirs: List[str] = []
            if ckpt_root:
                root_ckpt = os.path.join(ckpt_root, ckpt_name)
                if os.path.exists(root_ckpt):
                    candidate_dirs.append(root_ckpt)
            if os.path.isdir(output_dir):
                for subdir in os.listdir(output_dir):
                    subdir_path = os.path.join(output_dir, subdir)
                    if not os.path.isdir(subdir_path):
                        continue
                    ckpt_dir = os.path.join(subdir_path, ckpt_name)
                    if os.path.exists(ckpt_dir):
                        candidate_dirs.append(ckpt_dir)
            if _is_checkpoint_pinned(step, candidate_dirs):
                logger.info(f"Skipping cleanup for checkpoint-{step}: pinned under RISE_WORK_ROOT/.pins")
                continue
            eligible_for_workers.append(step)
            if is_hf_only and ckpt_root:
                root_ckpt = os.path.join(ckpt_root, ckpt_name)
                if not os.path.isfile(os.path.join(root_ckpt, _HF_PUBLISHED_MARKER)):
                    logger.info(f"Skipping local cleanup for checkpoint-{step}: HF publish marker missing")
                    continue
            driver_deletable[step] = candidate_dirs

        worker_skipped = set()
        actor_train = getattr(self, "actor_train", None)
        if eligible_for_workers and actor_train is not None and hasattr(actor_train, "cleanup_old_checkpoints"):
            worker_results = actor_train.cleanup_old_checkpoints(steps_to_delete=eligible_for_workers) or []
            for res in worker_results:
                if isinstance(res, dict):
                    worker_skipped.update(int(s) for s in (res.get("skipped") or []))

        for step, candidate_dirs in driver_deletable.items():
            if step in worker_skipped:
                logger.info(f"Skipping local cleanup for checkpoint-{step}: skipped by worker")
                continue
            for ckpt_dir in candidate_dirs:
                if os.path.exists(ckpt_dir):
                    try:
                        shutil.rmtree(ckpt_dir)
                        logger.info(f"Deleted old checkpoint: {ckpt_dir}")
                    except Exception as e:
                        logger.warning(f"Failed to delete checkpoint {ckpt_dir}: {e}")

    def download_models(self, *clusters: Cluster):
        node2pg: Dict[str, PlacementGroup] = {}
        node2model_names: Dict[str, set[str]] = defaultdict(set)
        pipeline_config = getattr(self, "pipeline_config", None)
        for cluster in clusters:
            assert cluster.placement_groups is not None
            is_reference_worker = _is_reference_worker_config(cluster.worker_config, pipeline_config)
            for pg_list in cluster.placement_groups:
                assert len(pg_list) > 0
                worker_nodes = set()
                for pg in pg_list:
                    node_rank = pg["node_rank"]
                    if node_rank not in worker_nodes:
                        worker_nodes.add(node_rank)
                        node2pg[node_rank] = pg["placement_group"]
                        if cluster.worker_config.model_args.model_name_or_path:
                            node2model_names[node_rank].add(cluster.worker_config.model_args.model_name_or_path)
                        if self.resume_from_checkpoint and not is_reference_worker:
                            node2model_names[node_rank].add(self.resume_from_checkpoint)
        ray.get(
            [
                download_models.options(
                    scheduling_strategy=PlacementGroupSchedulingStrategy(placement_group=node2pg[node_rank])
                ).remote(model_name_or_paths=model_names)
                for node_rank, model_names in node2model_names.items()
            ]
        )

@ray.remote
def download_models(model_name_or_paths: set[str]):
    with futures.ThreadPoolExecutor(max_workers=5) as thread_executor:
        futures.wait([thread_executor.submit(download_model, model_name_or_path)
                      for model_name_or_path in model_name_or_paths])
