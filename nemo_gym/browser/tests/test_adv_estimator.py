"""Unit tests for the env-invalid GRPO advantage estimator.

No verl install required — the estimator only needs torch and numpy.

    python3 nemo_gym/browser/tests/test_adv_estimator.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adv_estimator import compute_grpo_env_invalid_advantage as GRPO  # noqa: E402

GROUP = np.array(["g"] * 8)
RESPONSE_LEN = 4


def make_batch(scores, zero_mask_rows=(), env_invalid=None):
    rewards = torch.zeros(len(scores), RESPONSE_LEN)
    for i, s in enumerate(scores):
        rewards[i, -1] = s
    mask = torch.ones(len(scores), RESPONSE_LEN, dtype=torch.long)
    for i in zero_mask_rows:
        mask[i] = 0
    flags = None
    if env_invalid is not None:
        flags = torch.tensor(env_invalid, dtype=torch.bool)
    return rewards, mask, flags


def per_sample(adv, row):
    return float(adv[row].abs().max())


class ExplicitFlagTest(unittest.TestCase):
    def test_env_invalid_excluded_from_stats(self):
        """2/8 environment failures (under the breaker): stats over the 6 valid only."""
        rewards, mask, flags = make_batch(
            [1, 1, 0, 0, 0, 0, 0, 0],
            zero_mask_rows=(6, 7),
            env_invalid=[False] * 6 + [True] * 2,
        )
        adv, _ = GRPO(rewards, mask, GROUP, env_invalid=flags)
        # valid group [1,1,0,0,0,0]: adv(+) = (1 - 1/3) / std = 1.291
        self.assertAlmostEqual(per_sample(adv, 0), 1.291, places=3)
        self.assertAlmostEqual(per_sample(adv, 2), 0.645, places=3)
        for i in (6, 7):
            self.assertEqual(per_sample(adv, i), 0.0)

    def test_policy_empty_participates_in_baseline(self):
        """A zero-token policy stop is a real outcome: reward 0 stays in the baseline.

        Its own advantage is still 0 because every response token is loss-masked,
        and it must not count toward the invalid-fraction breaker.
        """
        rewards, mask, flags = make_batch(
            [1, 1, 0, 0, 0, 0, 0, 0],
            zero_mask_rows=(5, 6, 7),  # three policy-empty rows
            env_invalid=[False] * 8,  # none of them environment failures
        )
        adv, _ = GRPO(rewards, mask, GROUP, env_invalid=flags)
        # baseline over ALL 8 scores [1,1,0,0,0,0,0,0]: adv(+) = 1.620
        self.assertAlmostEqual(per_sample(adv, 0), 1.620, places=3)
        for i in (5, 6, 7):
            self.assertEqual(per_sample(adv, i), 0.0)
        self.assertAlmostEqual(per_sample(adv, 2), 0.540, places=3)

    def test_mixed_policy_empties_do_not_trip_breaker(self):
        """3 policy-empty + 5 normal keeps the group — mask inference would have dropped it."""
        rewards, mask, flags = make_batch(
            [1, 1, 0, 0, 0, 0, 0, 0],
            zero_mask_rows=(5, 6, 7),
            env_invalid=[False] * 8,
        )
        adv, _ = GRPO(rewards, mask, GROUP, env_invalid=flags)
        self.assertGreater(adv.abs().sum().item(), 0.0)

    def test_env_invalid_fraction_trips_breaker(self):
        """3/8 env-invalid = 0.375 > 0.25: whole group dropped."""
        rewards, mask, flags = make_batch(
            [1, 1, 0, 0, 0, 0, 0, 0],
            zero_mask_rows=(5, 6, 7),
            env_invalid=[False] * 5 + [True] * 3,
        )
        adv, _ = GRPO(rewards, mask, GROUP, env_invalid=flags)
        self.assertEqual(adv.abs().sum().item(), 0.0)

    def test_env_invalid_fraction_boundary_kept(self):
        """2/8 env-invalid = 0.25 is not > 0.25: group kept, stats over 6."""
        rewards, mask, flags = make_batch(
            [1, 1, 0, 0, 0, 0, 0, 0],
            zero_mask_rows=(6, 7),
            env_invalid=[False] * 6 + [True] * 2,
        )
        adv, _ = GRPO(rewards, mask, GROUP, env_invalid=flags)
        expected = (1 - 2 / 6) / (torch.tensor([1.0, 1, 0, 0, 0, 0]).std() + 1e-6)
        self.assertAlmostEqual(per_sample(adv, 0), float(expected), places=3)


class FallbackTest(unittest.TestCase):
    def test_none_flags_fall_back_to_mask_inference(self):
        """env_invalid=None reproduces the pre-fix mask heuristic."""
        rewards, mask, _ = make_batch([1, 1, 0, 0, 0, 0, 0, 0], zero_mask_rows=(6, 7))
        adv, _ = GRPO(rewards, mask, GROUP, env_invalid=None)
        self.assertAlmostEqual(per_sample(adv, 0), 1.291, places=3)

    def test_all_valid_matches_upstream_formula(self):
        """No invalid samples: identical to the unpatched estimator."""
        rewards, mask, flags = make_batch([1, 1, 0, 0, 0, 0, 0, 0], env_invalid=[False] * 8)
        adv, _ = GRPO(rewards, mask, GROUP, env_invalid=flags)
        scores = torch.tensor([1.0, 1, 0, 0, 0, 0, 0, 0])
        expected = (1 - scores.mean()) / (scores.std() + 1e-6)
        self.assertAlmostEqual(per_sample(adv, 0), float(expected), places=3)

    def test_min_valid_per_group_drop(self):
        """Only one valid sample left: baseline meaningless, group dropped."""
        rewards, mask, flags = make_batch(
            [1, 0, 0, 0, 0, 0, 0, 0],
            zero_mask_rows=range(1, 8),
            env_invalid=[False] + [True] * 7,
        )
        adv, _ = GRPO(rewards, mask, GROUP, env_invalid=flags)
        self.assertEqual(adv.abs().sum().item(), 0.0)


if __name__ == "__main__":
    sys.exit(unittest.main(verbosity=2))
