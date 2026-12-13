from collections import Counter
import os
import unittest

import numpy as np

from riftnet.env import RiftEnv
from riftnet.ppo import Config, start_weights, train


class StartWeightTests(unittest.TestCase):
    def test_inverse_power_of_mean_realm(self):
        pool = ("A", "B", "C")
        weights = start_weights(pool, {"A": [1, 1], "B": [4, 4], "C": []}, 0.5)
        raw = np.array([1.0, 0.5, 0.75])  # C has no episodes: the mean of the known weights
        np.testing.assert_allclose(weights, raw / raw.sum())

    def test_alpha_zero_is_uniform(self):
        weights = start_weights(("A", "B"), {"A": [1], "B": [9]}, 0.0)
        np.testing.assert_allclose(weights, [0.5, 0.5])

    def test_alpha_requires_random_start(self):
        with self.assertRaises(ValueError):
            train(None, Config(start_alpha=0.5, start_spell="Wolf"), None)
        with self.assertRaises(ValueError):
            train(None, Config(start_alpha=-1, start_spell="random"), None)


@unittest.skipUnless(os.environ.get("RIFTNET_GAME_DIR"), "set RIFTNET_GAME_DIR for engine integration tests")
class WeightedStartEngineTests(unittest.TestCase):
    def test_weighted_draw_follows_weights(self):
        pool = ("Lifedrain", "Wolf", "Magic Missile")
        env = RiftEnv(start_spell="random", start_pool=pool)
        self.addCleanup(env.close)
        env.start_weights = np.array([0.0, 1.0, 0.0])
        env.reset(seed=1)
        self.assertEqual(env.session.starting_spell, "Wolf")
        env.start_weights = np.array([0.8, 0.2, 0.0])
        counts = Counter()
        for seed in range(40):
            env.reset(seed=seed)
            counts[env.session.starting_spell] += 1
        self.assertEqual(counts["Magic Missile"], 0)
        self.assertGreater(counts["Lifedrain"], counts["Wolf"])

    def test_no_weights_keeps_uniform_draw(self):
        pool = ("Lifedrain", "Wolf", "Magic Missile")
        plain = RiftEnv(start_spell="random", start_pool=pool)
        weighted = RiftEnv(start_spell="random", start_pool=pool)
        self.addCleanup(plain.close)
        self.addCleanup(weighted.close)
        weighted.start_weights = np.zeros(3)  # unset weights fall back to the uniform draw
        for seed in range(5):
            plain.reset(seed=seed)
            weighted.reset(seed=seed)
            self.assertEqual(plain.session.starting_spell, weighted.session.starting_spell)


if __name__ == "__main__":
    unittest.main()
