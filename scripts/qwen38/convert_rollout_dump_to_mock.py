"""Convert a saved rollout JSONL dump into ROLL rollout_mock DataProto pickles.

The resulting directory can be used with::

    rollout_mock:
      enable: true
      mode: mock
      dump_dir: /path/to/mock_dir

`DynamicSamplingScheduler` then loads `train/step_000000.pkl` instead of
generating rollouts, which makes a fixed-rollout A/B comparison between two
training stacks independent of inference-stack sampling differences.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from roll.distributed.scheduler.protocol import DataProto  # noqa: E402
from roll.utils.functionals import postprocess_generate  # noqa: E402


def _object_array(values):
    arr = np.empty(len(values), dtype=object)
    for i, value in enumerate(values):
        arr[i] = value
    return arr


def _load_tokenizer(model_path: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        model_path,
        use_fast=True,
        split_special_tokens=False,
        trust_remote_code=True,
        padding_side="left",
    )


def convert_dump(
    dump_path: Path,
    out_dir: Path,
    tokenizer,
    prompt_length: int,
    response_length: int,
    template: str,
    enable_thinking: bool,
    expected_step=None,
):
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    batch_size = len(dump["id"])
    if expected_step is not None and int(dump["global_step"][0]) != expected_step:
        raise ValueError(f"{dump_path}: global_step={dump['global_step'][0]} != expected {expected_step}")
    if len(dump["messages"]) != batch_size or len(dump["sampling_params"]) != batch_size:
        raise ValueError(f"{dump_path}: inconsistent row counts")
    if template != "qwen3":
        raise ValueError(f"unsupported template {template!r}; replay converter currently supports qwen3")
    if not enable_thinking:
        raise ValueError("this converter expects the qwen3 thinking prompt used by the r34 run")

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = json.loads(dump["sampling_params"][0])["generation_config"]["pad_token_id"]
    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        eos_token_id = json.loads(dump["sampling_params"][0])["generation_config"]["eos_token_id"]
        if isinstance(eos_token_id, list):
            eos_token_id = eos_token_id[0]

    prompt_ids = []
    response_ids = []
    response_lengths = []
    for i in range(batch_size):
        messages = dump["messages"][i]
        if isinstance(messages, str):
            messages = json.loads(messages)
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        ids = tokenizer(text, add_special_tokens=True)["input_ids"]
        if not (5 < len(ids) <= prompt_length):
            raise ValueError(f"row {i}: prompt length {len(ids)} outside (5, {prompt_length}]")
        prompt_ids.append(ids)

        sp = dump["sampling_params"][i]
        if isinstance(sp, str):
            sp = json.loads(sp)
        out_ids = sp["output_token_ids"]
        if out_ids and isinstance(out_ids[0], list):
            if len(out_ids) != 1:
                raise ValueError(f"row {i}: expected one output sequence per dump row")
            out_ids = out_ids[0]
        if len(out_ids) > response_length:
            raise ValueError(f"row {i}: response length {len(out_ids)} > {response_length}")
        response_ids.append(out_ids)
        response_lengths.append(len(out_ids))

    # Preserve the original dump order: groups of num_return_sequences are adjacent
    # (reward_norm uses contiguous groups of n_sample).
    n_sample = int(json.loads(dump["sampling_params"][0])["generation_config"]["num_return_sequences"])
    if batch_size % n_sample != 0:
        raise ValueError(f"batch size {batch_size} is not divisible by num_return_sequences={n_sample}")
    for start in range(0, batch_size, n_sample):
        if len(set(dump["id"][start:start + n_sample])) != 1:
            raise ValueError(f"rows {start}:{start + n_sample} do not belong to one prompt group")

    prompt_input_ids = torch.full((batch_size, prompt_length), pad_token_id, dtype=torch.long)
    prompt_attention_mask = torch.zeros((batch_size, prompt_length), dtype=torch.long)
    for i, ids in enumerate(prompt_ids):
        prompt_input_ids[i, -len(ids):] = torch.tensor(ids, dtype=torch.long)
        prompt_attention_mask[i, -len(ids):] = 1
    prompt_position_ids = torch.clip(torch.cumsum(prompt_attention_mask, dim=-1) - 1, min=0, max=None)

    response_tensor = torch.full((batch_size, response_length), pad_token_id, dtype=torch.long)
    for i, ids in enumerate(response_ids):
        if ids:
            response_tensor[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)

    combined = torch.cat([prompt_input_ids, response_tensor], dim=1)
    sequence_length = prompt_length + response_length
    prompts_proto = DataProto.from_dict(
        tensors={
            "input_ids": prompt_input_ids,
            "attention_mask": prompt_attention_mask,
            "position_ids": prompt_position_ids,
        }
    )
    batch_proto = postprocess_generate(
        prompts=prompts_proto,
        output=combined,
        num_return_sequences=1,
        sequence_length=sequence_length,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        pad_to_seq_len=True,
    )

    scores = torch.tensor(dump["scores"], dtype=torch.float16)
    batch_proto.batch["scores"] = scores
    # ToMEvalChoiceRewardWorker returns +1 for correct, -1 otherwise (wrong or
    # unformatted); `scores` stores correct as 0/1.
    batch_proto.batch["response_level_rewards"] = 2 * scores - 1
    batch_proto.batch["token_level_rewards"] = torch.zeros_like(
        batch_proto.batch["responses"], dtype=torch.float16
    )

    non_tensor = {
        "domain": _object_array(dump["domain"]),
        "messages": _object_array(dump["messages"]),
        "id": _object_array(dump["id"]),
        "difficulty": _object_array(dump["difficulty"]),
        "ground_truth": _object_array(dump["ground_truth"]),
        "sampling_params": _object_array(dump["sampling_params"]),
        "tag": _object_array(dump["tag"]),
    }
    batch_proto.non_tensor_batch = non_tensor
    batch_proto.meta_info = {"metrics": {}}

    out_path = out_dir / "train" / f"step_{int(expected_step if expected_step is not None else dump['global_step'][0]):06d}.pkl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(batch_proto, f, protocol=pickle.HIGHEST_PROTOCOL)

    valid_response_lengths = batch_proto.batch["response_mask"].sum(dim=1).tolist()
    prompt_lengths = [len(x) for x in prompt_ids]
    print(
        json.dumps(
            {
                "step": int(dump["global_step"][0]),
                "rows": batch_size,
                "out": str(out_path),
                "prompt_len_mean": float(np.mean(prompt_lengths)),
                "prompt_len_min": int(np.min(prompt_lengths)),
                "prompt_len_max": int(np.max(prompt_lengths)),
                "response_len_mean": float(np.mean(response_lengths)),
                "response_len_min": int(np.min(response_lengths)),
                "response_len_max": int(np.max(response_lengths)),
                "response_mask_mean": float(np.mean(valid_response_lengths)),
                "score_mean": float(scores.float().mean().item()),
            }
        )
    )
    return batch_proto


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--steps", default=None, help="comma-separated steps; default all step_*.jsonl in dump-dir")
    parser.add_argument("--prompt-length", type=int, default=1536)
    parser.add_argument("--response-length", type=int, default=4096)
    parser.add_argument("--template", default="qwen3")
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    tokenizer = _load_tokenizer(args.model_path)
    if args.steps:
        steps = [int(x) for x in args.steps.split(",") if x.strip() != ""]
    else:
        steps = sorted(
            int(p.stem.split("_step_")[-1])
            for p in args.dump_dir.glob("rollout_dump_data.step_*.jsonl")
        )
    for step in steps:
        dump_path = args.dump_dir / f"rollout_dump_data.step_{step}.jsonl"
        if not dump_path.exists():
            raise FileNotFoundError(dump_path)
        convert_dump(
            dump_path=dump_path,
            out_dir=args.out_dir,
            tokenizer=tokenizer,
            prompt_length=args.prompt_length,
            response_length=args.response_length,
            template=args.template,
            enable_thinking=args.enable_thinking,
            expected_step=step,
        )


if __name__ == "__main__":
    main()
