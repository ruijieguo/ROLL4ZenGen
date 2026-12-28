"""Rule rewards for ToMEval choice and open-ended records."""

import json
import re

import torch

from roll.configs.worker_config import WorkerConfig
from roll.distributed.executor.worker import Worker
from roll.distributed.scheduler.decorator import Dispatch, register
from roll.distributed.scheduler.protocol import DataProto
from roll.models.model_providers import default_tokenizer_provider


_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
_CHOICES = re.compile(r"^[A-Z](?:,[A-Z])*$")
_TOKENS = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]", re.IGNORECASE)


def _choice_set(value):
    normalized = str(value).strip().upper()
    if not _CHOICES.fullmatch(normalized):
        return ()
    return tuple(sorted(set(normalized.split(","))))


def exact_choice_reward(response, ground_truth):
    matches = _BOXED.findall(response)
    expected = _choice_set(ground_truth)
    if not expected or not matches:
        return -1.0, False, False
    predicted = _choice_set(matches[-1])
    correct = predicted == expected
    return (1.0 if correct else -1.0), True, correct


def _answer_text(response: str) -> str:
    if "</think>" in response:
        response = response.rsplit("</think>", 1)[1]
    return response.strip()


def overlap_reward(response: str, ground_truth: str):
    predicted = _TOKENS.findall(_answer_text(response).lower())
    expected = _TOKENS.findall(str(ground_truth).lower())
    if not predicted or not expected:
        return -1.0, False, False
    expected_counts = {}
    for token in expected:
        expected_counts[token] = expected_counts.get(token, 0) + 1
    matched = 0
    for token in predicted:
        if expected_counts.get(token, 0):
            expected_counts[token] -= 1
            matched += 1
    precision = matched / len(predicted)
    recall = matched / len(expected)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return 2.0 * f1 - 1.0, True, f1 >= 0.5


class ToMEvalChoiceRewardWorker(Worker):
    def __init__(self, worker_config: WorkerConfig):
        super().__init__(worker_config=worker_config)
        self.rank_info.dp_rank = self.rank_info.rank
        self.rank_info.dp_size = self.rank_info.world_size
        self.tokenizer = default_tokenizer_provider(model_args=self.worker_config.model_args)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def initialize(self, pipeline_config):
        pass

    @register(dispatch_mode=Dispatch.DP_MP_COMPUTE, clear_cache=False)
    def compute_rewards(self, data: DataProto):
        rewards = []
        scores = []
        for response_tokens, ground_truth in zip(
            data.batch["responses"], data.non_tensor_batch["ground_truth"], strict=True
        ):
            response = self.tokenizer.decode(response_tokens, skip_special_tokens=False)
            reward, formatted, correct = exact_choice_reward(response, ground_truth)
            rewards.append(reward)
            scores.append(float(correct))
            self.logger.debug(json.dumps({"reward": reward, "formatted": formatted, "correct": correct}, ensure_ascii=False))
        return DataProto.from_dict(
            tensors={
                "token_level_rewards": torch.zeros_like(data.batch["responses"], dtype=torch.float16),
                "response_level_rewards": torch.tensor(rewards, dtype=torch.float16),
                "scores": torch.tensor(scores, dtype=torch.float16),
            }
        )


class ToMEvalOpenTextRewardWorker(ToMEvalChoiceRewardWorker):
    @register(dispatch_mode=Dispatch.DP_MP_COMPUTE, clear_cache=False)
    def compute_rewards(self, data: DataProto):
        rewards = []
        scores = []
        for response_tokens, ground_truth in zip(
            data.batch["responses"], data.non_tensor_batch["ground_truth"], strict=True
        ):
            response = self.tokenizer.decode(response_tokens, skip_special_tokens=False)
            reward, formatted, correct = overlap_reward(response, ground_truth)
            rewards.append(reward)
            scores.append(float(correct))
            self.logger.debug(json.dumps({"reward": reward, "formatted": formatted, "correct": correct}, ensure_ascii=False))
        return DataProto.from_dict(
            tensors={
                "token_level_rewards": torch.zeros_like(data.batch["responses"], dtype=torch.float16),
                "response_level_rewards": torch.tensor(rewards, dtype=torch.float16),
                "scores": torch.tensor(scores, dtype=torch.float16),
            }
        )
