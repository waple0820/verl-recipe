# Copyright 2026 Lexmount
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""GRPO advantage estimation that excludes environment failures from the baseline.

A live browser is a flaky environment. A rollout can end with reward 0 for two
very different reasons:

(a) **the environment broke** — browser session reset, `/close` transport
    failure, judge unreachable.  The policy never got a fair attempt.
(b) **the policy failed** — including the degenerate case where it emits a stop
    token immediately and produces a zero-token response.

Upstream GRPO cannot tell them apart, so an outage silently depresses the group
mean and *inflates* the advantage of whichever rollouts survived it.  Over a run
with 64 trajectories per step that is enough to steer the policy on noise.

This module keeps case (b) in the baseline — a zero-token stop is a real policy
outcome, and it carries no gradient anyway because every response token is
loss-masked — while removing case (a) from the group statistics entirely:

* environment-invalid samples get advantage 0 and do not enter mean/std;
* a whole group is dropped (all advantages 0) once its baseline stops being
  meaningful — fewer than ``LEXBROWSER_GRPO_MIN_VALID_PER_GROUP`` valid samples
  remain, or the invalid fraction exceeds
  ``LEXBROWSER_INVALID_GROUP_MAX_FRACTION`` (a baseline computed while more than
  a quarter of the group hit infrastructure failures describes the outage, not
  the task).

Validity is carried by an **explicit flag** (``lexbrowser_invalid_sample`` in
``non_tensor_batch``), never inferred from an all-zero ``response_mask`` — that
heuristic is exactly what conflates (a) with (b).  The mask heuristic survives
only as a fallback for callers that cannot supply the flag.

The estimator is registered under ``grpo_env_invalid`` and is also reachable
through the plain ``grpo`` estimator whenever the flags are present — see
``patches.install()``.
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any, Optional

import numpy as np
import torch

DEFAULT_MIN_VALID_PER_GROUP = 2
DEFAULT_INVALID_GROUP_MAX_FRACTION = 0.25

INVALID_SAMPLE_KEY = "lexbrowser_invalid_sample"
"""``non_tensor_batch`` key holding one bool per sample: True = environment failure."""


def _thresholds() -> tuple[int, float]:
    min_valid = int(os.environ.get("LEXBROWSER_GRPO_MIN_VALID_PER_GROUP", DEFAULT_MIN_VALID_PER_GROUP))
    max_invalid = float(os.environ.get("LEXBROWSER_INVALID_GROUP_MAX_FRACTION", DEFAULT_INVALID_GROUP_MAX_FRACTION))
    return min_valid, max_invalid


def compute_grpo_env_invalid_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
    config: Optional[Any] = None,
    env_invalid: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Outcome-supervised GRPO advantage, computed over valid samples only.

    Args:
        token_level_rewards: ``(bs, response_length)`` outcome reward per token.
        response_mask: ``(bs, response_length)`` loss mask over response tokens.
        index: ``(bs,)`` group id (``uid``) per sample.
        epsilon: numerical floor added to the group std.
        norm_adv_by_std_in_grpo: divide the centred score by the group std.
        config: unused, kept for signature compatibility with verl estimators.
        env_invalid: ``(bs,)`` bool, True where the environment failed.  When
            ``None``, falls back to treating an all-zero ``response_mask`` as
            invalid, which reproduces pre-fix behaviour.

    Returns:
        ``(advantages, returns)``, both ``(bs, response_length)``.
    """
    scores = token_level_rewards.sum(dim=-1)

    if env_invalid is not None:
        sample_is_valid = ~env_invalid.to(response_mask.device).bool()
    else:
        sample_is_valid = response_mask.sum(dim=-1) > 0

    min_valid_per_group, max_invalid_fraction = _thresholds()

    id2score = defaultdict(list)
    id2total: dict[Any, int] = defaultdict(int)
    id2mean = {}
    id2std = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2total[index[i]] += 1
            if sample_is_valid[i]:
                id2score[index[i]].append(scores[i])
        dropped_groups = {
            idx
            for idx, total in id2total.items()
            if len(id2score.get(idx, ())) < min_valid_per_group
            or (total - len(id2score.get(idx, ()))) / total > max_invalid_fraction
        }
        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                scores_tensor = torch.stack(id2score[idx])
                id2mean[idx] = torch.mean(scores_tensor)
                id2std[idx] = torch.std(scores_tensor)
        for i in range(bsz):
            if not sample_is_valid[i] or index[i] in dropped_groups:
                scores[i] = torch.zeros_like(scores[i])
            elif norm_adv_by_std_in_grpo:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
            else:
                scores[i] = scores[i] - id2mean[index[i]]
        scores = scores.unsqueeze(-1) * response_mask

    return scores, scores


def env_invalid_flags(non_tensor_batch: dict, device: torch.device) -> Optional[torch.Tensor]:
    """Read the explicit invalid flags out of a DataProto's ``non_tensor_batch``.

    Returns ``None`` when the key is absent, which makes the estimator fall back
    to upstream behaviour for datasets that do not produce the flag.
    """
    flags = non_tensor_batch.get(INVALID_SAMPLE_KEY)
    if flags is None:
        return None
    return torch.tensor([bool(flag) for flag in flags], dtype=torch.bool, device=device)


def register() -> None:
    """Register the estimator with verl under ``grpo_env_invalid``.

    Importing verl is deferred so the estimator stays unit-testable without a
    verl install.
    """
    from verl.trainer.ppo.core_algos import register_adv_est

    try:
        register_adv_est("grpo_env_invalid")(compute_grpo_env_invalid_advantage)
    except ValueError:
        # Already registered (idempotent re-import).
        pass
