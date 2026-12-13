import copy
import os
from pathlib import Path
import random
from types import SimpleNamespace
import unittest
import zlib

import numpy as np

from riftnet import replay
from riftnet.adapter import (ABORT_DEPLOY, ACTION_COUNT, CAST_OFFSET, DEPLOY_OFFSET, MOVES, PASS_SLOT,
                             Action, HeadlessSession, IllegalAction, action_slot, decode)
from riftnet.install import discover


class ReplayContractTests(unittest.TestCase):
    def test_action_slots_round_trip(self):
        for slot in range(ACTION_COUNT):
            self.assertEqual(action_slot(decode(slot)), slot)
        with self.assertRaises(IllegalAction):
            action_slot(Action("cast", -1, 0))
        self.assertEqual(ABORT_DEPLOY, 3573)
        self.assertEqual(decode(ABORT_DEPLOY), Action("abort_deploy"))

    def test_monster_id_and_unit_features(self):
        from riftnet.env import DAMAGE_TAGS, MONSTER_ID_BUCKETS, UNIT_FEATURES, _unit_features, monster_id

        name = "도깨비"
        self.assertEqual(monster_id(name), 1 + zlib.crc32(name.encode("utf-8")) % (MONSTER_ID_BUCKETS - 1))
        unit = SimpleNamespace(max_hp=20000, cur_hp=100, shields=5, flying=True, is_boss=True,
                               resists={"Fire": 150, "Ice": -50},
                               spells=[SimpleNamespace(damage=200), SimpleNamespace(range=9)])
        features = dict(zip(UNIT_FEATURES, _unit_features(unit, DAMAGE_TAGS)))
        self.assertEqual(features["max_hp"], 1)
        self.assertGreater(features["cur_hp"], 0)
        self.assertLess(features["cur_hp"], 1)
        self.assertEqual(features["shields"], 0.25)
        self.assertTrue(features["flying"] and features["is_boss"])
        self.assertFalse(features["is_lair"] or features["stationary"])
        self.assertEqual((features["resist_fire"], features["resist_ice"], features["resist_dark"]), (1, -.5, 0))
        self.assertEqual((features["damage"], features["range"]), (1, .5))

    def test_comparison_reports_first_changed_state(self):
        expected = {"fingerprint": "test", "seed": 42, "initial": {"turn": 1}, "steps": []}
        replay.append_step(expected, Action("pass"), {"units": [{"hp": 5}]})
        actual = copy.deepcopy(expected)
        actual["steps"][0]["state"]["units"][0]["hp"] = 4
        result = replay.compare(expected, actual)
        self.assertEqual((result["step"], result["path"], result["actual"]), (1, "step.state.units[0].hp", 4))

    def test_comparison_reports_first_unreplayed_action(self):
        expected = {"fingerprint": "test", "seed": 42, "initial": {"turn": 1}, "steps": []}
        replay.append_step(expected, Action("pass"), {"turn": 2})
        actual = {**expected, "steps": [], "error": "GUI rejected action 1"}
        result = replay.compare(expected, actual)
        self.assertFalse(result["matched"])
        self.assertEqual((result["step"], result["path"], result["actual_error"]),
                         (1, "steps.length", "GUI rejected action 1"))


@unittest.skipUnless(os.environ.get("RIFTNET_GAME_DIR"), "set RIFTNET_GAME_DIR for engine integration tests")
class EngineIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.installation = discover()

    def test_headless_replay_enters_and_deploys_in_realm_two(self):
        trace = replay.record(self.installation, seed=42, max_steps=120)
        self.assertEqual(trace["initial"]["player"]["spells"][0]["type"], "MagicMissile")
        self.assertTrue(any(step["state"]["cleared"] for step in trace["steps"]))
        self.assertTrue(any(step["state"]["phase"] == "deploy" for step in trace["steps"]))
        self.assertEqual(trace["steps"][-1]["action"]["kind"], "deploy")
        self.assertEqual(trace["steps"][-1]["state"]["realm"], 2)
        self.assertTrue(replay.compare(trace, replay.play(self.installation, trace))["matched"])

    def test_interleaved_sessions_keep_rng_and_workspace_isolated(self):
        cwd, rng = Path.cwd(), random.getstate()
        with HeadlessSession(self.installation) as first, HeadlessSession(self.installation) as second:
            first.reset(42)
            for _ in range(3):
                first.step(Action("pass"))
            second.reset(42)
            for _ in range(3):
                second.step(Action("pass"))
            self.assertEqual(replay.snapshot(first.game, first.engine), replay.snapshot(second.game, second.engine))
        self.assertEqual(Path.cwd(), cwd)
        self.assertEqual(random.getstate(), rng)

    def test_gym_replay_and_action_mask(self):
        from riftnet.env import RiftEnv

        trace = replay.record(self.installation, seed=42, max_steps=120)
        env = RiftEnv(self.installation.path)
        try:
            obs, _ = env.reset(seed=42)
            self.assertTrue(env.observation_space.contains(obs))
            with self.assertRaises(IllegalAction):
                env.step(DEPLOY_OFFSET)
            for entry in trace["steps"]:
                slot = action_slot(Action(**entry["action"]))
                self.assertTrue(env.action_masks()[slot])
                obs, reward, terminated, truncated, info = env.step(slot)
                self.assertTrue(env.observation_space.contains(obs))
                if entry["state"]["phase"] == "deploy":
                    self.assertFalse(env.action_masks()[:DEPLOY_OFFSET].any())
            self.assertEqual((reward, terminated, truncated, info["outcome"]), (1, True, False, "clear"))
            self.assertFalse(env.action_masks().any())
        finally:
            env.close()

    def test_exhausted_casts_and_step_limit(self):
        from riftnet.env import RiftEnv

        env = RiftEnv(self.installation.path, max_steps=1)
        try:
            env.reset(seed=42)
            self.assertTrue(env.action_masks()[CAST_OFFSET:DEPLOY_OFFSET].any())
            env.session.game.p1.spells[0].cur_charges = 0
            env._update_mask()
            self.assertFalse(env.action_masks()[CAST_OFFSET:DEPLOY_OFFSET].any())
            _, reward, terminated, truncated, info = env.step(PASS_SLOT)
            self.assertEqual((reward, terminated, truncated, info["outcome"]), (0, False, True, "step_limit"))
        finally:
            env.close()

    def test_auto_preview_reads_every_open_rift_once_the_realm_clears(self):
        from riftnet.env import PORTAL_FEATURES, RiftEnv
        from riftnet.policies import explorer

        env = RiftEnv(self.installation.path, max_steps=200, auto_spend=True, shaping=True,
                      portal_info=True, auto_preview=True)
        self.addCleanup(env.close)
        obs, info = env.reset(seed=100003)
        game = env.session.game
        level = game.cur_level
        previewed = PORTAL_FEATURES.index("previewed")
        self.assertFalse(obs["portals"].any())
        rng = random.Random(1)
        while not game.level_cleared:
            slot = explorer(env.session, tuple(np.flatnonzero(info["action_mask"])), rng)
            obs, reward, terminated, truncated, info = env.step(slot)
            self.assertFalse(terminated or truncated)
        portals = [prop for prop in level.props
                   if isinstance(prop, env.session.engine.Level.Portal) and not prop.locked]
        self.assertGreater(len(portals), 1)
        self.assertEqual(obs["portals"][previewed].sum(), len(portals))
        cached = {id(portal): portal.next_level for portal in portals}
        self.assertTrue(all(cached.values()))
        while not game.deploying:
            slot = explorer(env.session, tuple(np.flatnonzero(info["action_mask"])), rng)
            obs, reward, terminated, truncated, info = env.step(slot)
        # Entering a rift shows the realm generated at preview time.
        self.assertIs(game.next_level, cached[id(level.cur_portal)])

    def test_rift_preview_abort_and_reenter_cached_realm(self):
        from riftnet.env import PORTAL_FEATURES, RiftEnv, monster_id
        from riftnet.policies import explorer

        env = RiftEnv(self.installation.path, max_steps=200, auto_spend=True, shaping=True,
                      monster_info=True, portal_info=True)
        self.addCleanup(env.close)
        obs, info = env.reset(seed=100003)
        game = env.session.game
        level = game.cur_level
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(env.action_space.n, ACTION_COUNT)
        self.assertFalse(obs["portal_ids"].any())
        self.assertFalse(obs["portals"].any())
        with self.assertRaises(IllegalAction):
            env.step(ABORT_DEPLOY)
        rng = random.Random(1)
        while not game.deploying:
            slot = explorer(env.session, tuple(np.flatnonzero(info["action_mask"])), rng)
            obs, reward, terminated, truncated, info = env.step(slot)
            self.assertFalse(terminated or truncated)
        self.assertTrue(game.level_cleared)
        self.assertEqual(reward, 0)
        preview = game.next_level
        portal = level.cur_portal
        self.assertIs(portal.next_level, preview)
        self.assertTrue(info["action_mask"][ABORT_DEPLOY])
        self.assertFalse(info["action_mask"][:DEPLOY_OFFSET].any())
        self.assertTrue(env.observation_space.contains(obs))
        self.assertFalse(obs["board"][2].any())
        for tile in preview.iter_tiles():
            if tile.unit is not None:
                self.assertEqual(obs["unit_ids"][tile.y, tile.x], monster_id(tile.unit.name))

        turn, steps = level.turn_no, info["steps"]
        obs, reward, terminated, truncated, info = env.step(ABORT_DEPLOY)
        self.assertFalse(terminated or truncated or game.deploying)
        self.assertEqual((reward, info["realm"], info["turn"], info["steps"]), (0, 1, turn, steps + 1))
        self.assertIs(game.cur_level, level)
        self.assertIsNone(game.next_level)
        self.assertIsNone(level.cur_portal)
        self.assertFalse(info["action_mask"][ABORT_DEPLOY])
        summary = dict(zip(PORTAL_FEATURES, obs["portals"][:, portal.y, portal.x]))
        self.assertEqual(summary["previewed"], 1)
        self.assertGreater(summary["enemy_max_hp"], 0)
        self.assertGreater(summary["enemy_count"], 0)
        self.assertEqual(obs["portals"][PORTAL_FEATURES.index("previewed")].sum(), 1)
        self.assertTrue(obs["portal_ids"].any())

        away = next(slot for slot in np.flatnonzero(info["action_mask"][:PASS_SLOT])
                    if not isinstance(level.tiles[portal.x + MOVES[slot][0]][portal.y + MOVES[slot][1]].prop,
                                      env.session.engine.Level.Portal))
        dx, dy = MOVES[away]
        env.step(away)
        _, reward, *_, info = env.step(MOVES.index((-dx, -dy)))
        self.assertEqual(reward, 0)
        self.assertIs(game.next_level, preview)
        deploy = explorer(env.session, tuple(np.flatnonzero(info["action_mask"])), rng)
        self.assertTrue(DEPLOY_OFFSET <= deploy < ABORT_DEPLOY)
        _, _, terminated, truncated, info = env.step(deploy)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["realm"], 2)
        self.assertIs(game.cur_level, preview)


if __name__ == "__main__":
    unittest.main()
