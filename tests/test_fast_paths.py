import os
import random
import unittest

import numpy as np

from riftnet.adapter import _legal_actions, legal_actions
from riftnet.env import RiftEnv, _distance_maps_reference, distance_maps
from riftnet.policies import explorer


class FastPathsTest(unittest.TestCase):
    def test_distances_match_breadth_first_reference(self):
        rng = np.random.default_rng(0)
        for trial in range(100):
            shape = (18, 18) if trial % 2 else (13, 20)
            walkable = rng.random(shape) < rng.uniform(0.3, 0.95)
            goals = rng.random((3, *shape)) < rng.choice([0.0, 0.005, 0.02, 0.1])
            with self.subTest(trial=trial):
                np.testing.assert_array_equal(distance_maps(walkable, goals),
                                              _distance_maps_reference(walkable, goals))

    @unittest.skipUnless(os.environ.get("RIFTNET_GAME_DIR"), "set RIFTNET_GAME_DIR for engine integration tests")
    def test_ordered_legal_slots_match_per_tile_reference(self):
        env = RiftEnv(max_steps=100, until_realm=None, auto_spend=True, portal_info=True)
        rng = random.Random(123)
        try:
            _, info = env.reset(seed=100000)
            for step in range(100):
                session = env.session
                with session.scope(), self.subTest(step=step):
                    args = session.game, session.engine
                    self.assertEqual(legal_actions(*args), _legal_actions(*args))
                slots = tuple(np.flatnonzero(info["action_mask"]).tolist())
                action = explorer(session, slots, rng)
                _, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    _, info = env.reset(seed=100001 + step)
        finally:
            env.close()

