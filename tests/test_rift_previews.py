import random
import unittest

import numpy as np

from riftnet.adapter import Action, action_slot, open_rifts
from riftnet.env import RiftEnv
from riftnet.policies import explorer


class RiftPreviewTest(unittest.TestCase):
    def test_every_preview_matches_the_board_after_entry(self):
        env = RiftEnv(full_info=True, monster_info=True, distance_maps=True, rift_choice=True,
                      portal_info=True, auto_preview=True, auto_spend=True, until_realm=None,
                      max_steps=200)
        self.addCleanup(env.close)
        for selected in range(3):
            with self.subTest(selected=selected):
                obs, info = env.reset(seed=100003)
                self.assertEqual(obs["rift_previews"], ())
                game, engine = env.session.game, env.session.engine
                rng = random.Random(1)
                while not game.level_cleared:
                    obs, info = self.play(env, info, rng)
                self.assertTrue(env.observation_space.contains(obs))
                rifts = open_rifts(game, engine)
                self.assertEqual(len(rifts), 3)
                by_tile = {preview["tile"]: preview for preview in obs["rift_previews"]}
                self.assertEqual(set(by_tile), {18 * y + x for x, y in rifts})
                x, y = rifts[selected]
                expected = by_tile[18 * y + x]
                obs, _, _, _, info = env.step(action_slot(Action("choose_rift", x, y)))
                self.assertEqual(obs["rift_previews"], ())
                while not game.deploying:
                    obs, info = self.play(env, info, rng)
                self.assertEqual(obs["rift_previews"], ())
                for key, value in expected.items():
                    if key != "tile":
                        np.testing.assert_array_equal(obs[key], value, err_msg=key)

    def play(self, env, info, rng):
        action = explorer(env.session, tuple(np.flatnonzero(info["action_mask"])), rng,
                          chosen_rift=env._chosen_rift)
        obs, _, terminated, truncated, info = env.step(action)
        self.assertFalse(terminated or truncated)
        return obs, info
