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
"""Runtime patches this recipe applies to verl, in the style of ``nemo_gym/server_patch.py``.

Three patches, all applied by :func:`install`, all idempotent:

1. :func:`_patch_process_group_timeout` — PyTorch's implicit Gloo timeout is 30
   minutes.  A sharded FSDP checkpoint for an 8B policy is ~92 GB and can
   legitimately take longer to write through shared storage, after which the
   whole job dies on a collective timeout.  Makes the timeout explicit and
   operator-controlled (``VERL_PROCESS_GROUP_TIMEOUT_SECONDS``, default 7200).

2. :func:`_patch_agent_loop_output` — two crashes reachable from a browser
   rollout, neither reachable from the text-only agent loops verl ships with:

   * a rollout whose response is zero tokens (policy emits a stop token on the
     first step) makes ``rm_scores[-1] = reward_score`` raise ``IndexError``;
   * an agent loop that returns no ``extra_fields`` makes
     ``output["extra_fields"]`` raise ``KeyError``.

3. :func:`_patch_compute_advantage` — routes GRPO through
   :mod:`adv_estimator` whenever the batch carries explicit
   ``lexbrowser_invalid_sample`` flags, so environment failures stay out of the
   group baseline.  Batches without the flag are untouched and use upstream
   GRPO.

Because verl runs rollout and worker code in separate Ray processes, a
driver-side import is not enough: patch 1 runs inside worker processes and
patch 2 inside agent-loop actors.  ``sitecustomize.py`` next to this file puts
:func:`install` on every interpreter start; ``submit_browser.sh`` adds this
directory to ``PYTHONPATH`` so that file is picked up.

Patched against the verl commit pinned in ``REQUIRED_VERL.txt``.  Patch 2
replaces a whole method, so bumping the pin means re-checking it against
upstream.
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_PROCESS_GROUP_TIMEOUT_SECONDS = 7200

_INSTALLED = False


def _adv_estimator_module():
    """Import the sibling estimator module.

    ``sitecustomize.py`` imports this file as a top-level module (this directory
    is on ``PYTHONPATH``), while the recipe entrypoint imports it as part of the
    package, so support both.
    """
    try:
        from . import adv_estimator
    except ImportError:
        import adv_estimator
    return adv_estimator


def _patch_process_group_timeout() -> None:
    """Give Ray worker process groups an explicit, operator-controlled timeout."""
    import verl.utils.distributed as verl_distributed

    original = verl_distributed.initialize_global_process_group_ray
    if getattr(original, "_lexbrowser_patched", False):
        return

    def initialize_global_process_group_ray(timeout_second=None, backend=None):
        if timeout_second is None:
            timeout_second = int(
                os.environ.get(
                    "VERL_PROCESS_GROUP_TIMEOUT_SECONDS",
                    DEFAULT_PROCESS_GROUP_TIMEOUT_SECONDS,
                )
            )
        if timeout_second <= 0:
            raise ValueError("VERL_PROCESS_GROUP_TIMEOUT_SECONDS must be positive")
        return original(timeout_second=timeout_second, backend=backend)

    initialize_global_process_group_ray._lexbrowser_patched = True
    verl_distributed.initialize_global_process_group_ray = initialize_global_process_group_ray


def _patch_agent_loop_output() -> None:
    """Make ``AgentLoopOutput.as_dict`` survive zero-token and extra-field-less rollouts."""
    import torch

    from verl.experimental.agent_loop.agent_loop import AgentLoopOutput

    if getattr(AgentLoopOutput.as_dict, "_lexbrowser_patched", False):
        return

    def as_dict(self) -> dict[str, Any]:
        """Convert agent loop output to a dictionary.

        Ported from the pinned verl commit; the two ``# lexbrowser`` lines are
        the only changes.
        """
        output = self.model_dump(exclude_unset=True)

        output["prompts"] = torch.tensor(output.pop("prompt_ids"), dtype=torch.int64)
        output["responses"] = torch.tensor(output.pop("response_ids"), dtype=torch.int64)
        output["response_mask"] = torch.tensor(output.pop("response_mask"), dtype=torch.int64)

        response_logprobs = output.pop("response_logprobs", None)
        if response_logprobs is not None:
            output["rollout_log_probs"] = torch.tensor(response_logprobs, dtype=torch.float32)

        routed_experts = output.pop("routed_experts", None)
        if routed_experts is not None:
            output["routed_experts"] = torch.tensor(routed_experts, dtype=torch.int64)

        # rm_scores: reward score for each token
        reward_score = output.pop("reward_score", None)
        if reward_score is not None:
            rm_scores = torch.zeros_like(output["response_mask"], dtype=torch.float32)
            if rm_scores.numel():  # lexbrowser: a zero-token response has no last token
                rm_scores[-1] = reward_score
            output["rm_scores"] = rm_scores

        extra_fields = output.setdefault("extra_fields", {})  # lexbrowser: may be absent
        teacher_ids, teacher_logprobs = (
            extra_fields.pop("teacher_ids", None),
            extra_fields.pop("teacher_logprobs", None),
        )
        if teacher_ids is not None:
            output["teacher_ids"] = teacher_ids
        if teacher_logprobs is not None:
            output["teacher_logprobs"] = teacher_logprobs
        return output

    as_dict._lexbrowser_patched = True
    AgentLoopOutput.as_dict = as_dict


def _patch_compute_advantage() -> None:
    """Route GRPO through the env-invalid estimator when the batch carries the flags."""
    import verl.trainer.ppo.ray_trainer as ray_trainer
    from verl.trainer.ppo.core_algos import AdvantageEstimator

    adv_est_mod = _adv_estimator_module()

    original = ray_trainer.compute_advantage
    if getattr(original, "_lexbrowser_patched", False):
        return

    # verl calls this with every argument as a keyword; keep `adv_estimator`
    # named so the call site keeps working, and forward everything untouched
    # whenever the batch has no explicit flags.
    def compute_advantage(data, adv_estimator=None, *args, **kwargs):
        is_grpo = adv_estimator in (AdvantageEstimator.GRPO, "grpo", "grpo_env_invalid")
        flags = None
        if is_grpo:
            flags = adv_est_mod.env_invalid_flags(data.non_tensor_batch, data.batch["response_mask"].device)
        if flags is None:
            return original(data, adv_estimator, *args, **kwargs)

        advantages, returns = adv_est_mod.compute_grpo_env_invalid_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=kwargs.get("norm_adv_by_std_in_grpo", True),
            config=kwargs.get("config"),
            env_invalid=flags,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        return data

    compute_advantage._lexbrowser_patched = True
    ray_trainer.compute_advantage = compute_advantage


def install() -> None:
    """Apply every patch this recipe needs.  Safe to call more than once."""
    global _INSTALLED
    if _INSTALLED:
        return
    _patch_process_group_timeout()
    _patch_agent_loop_output()
    _patch_compute_advantage()
    try:
        _adv_estimator_module().register()
    except Exception:  # pragma: no cover - registration is best-effort
        logger.exception("failed to register the grpo_env_invalid advantage estimator")
    _INSTALLED = True
    logger.info("lexbrowser recipe patches installed")
