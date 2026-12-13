import os
import random
import unittest
from copy import deepcopy
from importlib import import_module

import numpy as np

from riftnet.adapter import ABORT_DEPLOY, CAST_OFFSET, DEPLOY_OFFSET, PASS_SLOT, Action, action_slot
from riftnet.env import RiftEnv
from riftnet.snapshots import miniboss_names, restore_entry, snapshot_entry


@unittest.skipUnless(os.environ.get("RIFTNET_GAME_DIR"), "set RIFTNET_GAME_DIR for engine integration tests")
class SnapshotEngineTests(unittest.TestCase):
    def make_env(self, **kwargs):
        env = RiftEnv(until_realm=None, shaping=True, pin_unit_hashes=True,
                      full_info=True, rift_choice=True, portal_info=True, auto_preview=True,
                      shop_anytime=True, shrines=True, craft_choice=True, start_spell="Wolf",
                      forced_prob=1, forced_max=2, bonus_practice=1, evaluation_metrics=True, **kwargs)
        self.addCleanup(env.close)
        return env

    def deploy_miniboss(self, env, realm=5):
        game = env.session.game
        with env.session.scope():
            generator = import_module("LevelGen").LevelGenerator
            names = miniboss_names()
            for seed in range(20):
                params = generator(realm, game=game, seed=seed)
                if not any(boss.name in names for boss in params.bosses):
                    continue
                level = params.make_level()
                if any(unit.name in names for unit in level.units):
                    break
            else:
                self.fail("the engine generated no placed miniboss")
            game.level_num = realm - 1
            game.next_level, game.deploying = level, True
            game.p1.xp = 7
            env._choosing_rift = False
        env._update_mask()
        start = level.start_pos
        slot = action_slot(Action("deploy", start.x, start.y))
        if not env.action_masks()[slot]:
            slot = next(int(index) for index in np.flatnonzero(env.action_masks())
                        if DEPLOY_OFFSET <= index < ABORT_DEPLOY)
        observation, _, terminated, truncated, info = env.step(slot)
        self.assertFalse(terminated or truncated)
        return observation, info

    def snapshot(self, env):
        with env.session.scope():
            return snapshot_entry(env)

    def restore(self, env, payload):
        restore_entry(env, payload)
        return env._observation(), env._info()

    def assert_state_equal(self, expected, actual):
        if isinstance(expected, dict):
            self.assertEqual(expected.keys(), actual.keys())
            for key in expected:
                self.assert_state_equal(expected[key], actual[key])
        elif isinstance(expected, tuple):
            self.assertEqual(len(expected), len(actual))
            for left, right in zip(expected, actual):
                self.assert_state_equal(left, right)
        elif isinstance(expected, np.ndarray):
            np.testing.assert_array_equal(expected, actual)
        else:
            self.assertEqual(expected, actual)

    def test_miniboss_name_lookup_leaves_global_rng_untouched(self):
        env = self.make_env()
        env.reset(seed=16)
        with env.session.scope():
            miniboss_names.cache_clear()
            state = random.getstate()
            self.assertTrue(miniboss_names())
            self.assertEqual(state, random.getstate())

    def test_snapshot_preserves_reroll_state_and_counters(self):
        env = self.make_env(rift_reroll=True)
        env.reset(seed=16)
        env.session.game.rift_rerolls_used.add(4)
        env._reroll_available_realms.add(4)
        env._rift_rerolls = 2
        _, info = self.deploy_miniboss(env)
        self.assertEqual(info["rift_rerolls"], 2)
        payload = self.snapshot(env)
        env.session.game.rift_rerolls = 4
        env._rift_rerolls = 0
        env._reroll_available_realms.clear()
        obs, info = self.restore(env, payload)
        self.assertEqual(obs["rift_rerolls"].tolist(), [0])
        self.assertEqual(env.session.game.rift_rerolls_used, {4})
        self.assertEqual((info["rift_rerolls"], info["reroll_available_realms"], info["rerolled_realms"]), (2, 1, 1))

    def test_round_trip_has_identical_trajectory_with_same_rng(self):
        env = self.make_env()
        env.reset(seed=16)
        observation, info = self.deploy_miniboss(env)
        game = env.session.game
        payload = self.snapshot(env)
        rng = env.session._rng
        counters = deepcopy(env.session._unit_hash_counter)
        slots = []
        trajectory = []
        for _ in range(6):
            choices = np.flatnonzero(env.action_masks()[CAST_OFFSET:DEPLOY_OFFSET])
            slot = int(choices[len(choices) // 2]) + CAST_OFFSET if len(choices) else PASS_SLOT
            result = env.step(slot)
            slots.append(slot)
            trajectory.append((result, env.session._rng, game.cur_level.random.getstate()))
            if result[2] or result[3]:
                break

        env.session._rng = rng
        reset_obs, reset_info = self.restore(env, payload)
        self.assert_state_equal(observation, reset_obs)
        self.assert_state_equal({key: info[key] for key in reset_info}, reset_info)
        self.assertEqual(env.session._rng, rng)
        self.assertEqual(env.session._unit_hash_counter.__reduce__(), counters.__reduce__())
        game2 = env.session.game
        self.assertIsNot(game, game2)
        self.assertIsNot(game.p1, game2.p1)
        self.assertIsNot(game.cur_level.event_manager, game2.cur_level.event_manager)
        self.assertIs(game2.cur_level.random, game2.cur_level.gen_params.random)
        for spell in game2.p1.spells:
            self.assertTrue(any(spell is item for item in game2._riftnet_shop_catalogs[0]))
        for slot, expected in zip(slots, trajectory):
            result = env.step(slot)
            self.assert_state_equal(expected, (result, env.session._rng, game2.cur_level.random.getstate()))


if __name__ == "__main__":
    unittest.main()
