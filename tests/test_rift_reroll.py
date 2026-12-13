import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from riftnet.adapter import (REROLL_RIFTS, SHOP_DONE, Action, action_slot, can_reroll_rifts,
                             decode, open_rifts, preview_open_rifts)
from riftnet.env import RiftEnv
from riftnet.ppo import build, load_into


class RerollPolicyTests(unittest.TestCase):
    def test_requires_rift_choice_and_round_trips_slot(self):
        self.assertEqual(decode(REROLL_RIFTS), Action("reroll_rifts"))
        self.assertEqual(action_slot(Action("reroll_rifts")), REROLL_RIFTS)
        with self.assertRaisesRegex(ValueError, "rift_choice"):
            RiftEnv(rift_reroll=True)
        with self.assertRaisesRegex(ValueError, "rift_choice"):
            build({"width": 8, "rift_reroll": True})

    def test_checkpoints_grow_with_rare_learnable_reroll(self):
        for name in ("fi-s10.pt", "fi-s11-partial.pt"):
            path = Path(__file__).resolve().parents[1] / "artifacts" / name
            if not path.is_file():
                continue
            with self.subTest(checkpoint=name):
                checkpoint = torch.load(path, weights_only=True, map_location="cpu")
                model = build({**checkpoint["config"], "rift_reroll": True})
                load_into(model, checkpoint["model"])
                head = model.rift_reroll_head
                features = torch.ones(1, model.width + 1)
                score = head(features)
                self.assertEqual(score.item(), -6)
                score.backward()
                self.assertTrue(torch.all(head.weight.grad == 1))

    def test_engine_conditions(self):
        game = SimpleNamespace(level_cleared=True, deploying=False, gameover=False, victory=False,
                               rift_rerolls=2, cur_level=SimpleNamespace(cur_shop=None), is_awaiting_input=lambda: True)
        self.assertTrue(can_reroll_rifts(game))
        for key, value in dict(level_cleared=False, deploying=True, gameover=True, victory=True,
                               rift_rerolls=0, is_awaiting_input=lambda: False).items():
            with self.subTest(key=key):
                self.assertFalse(can_reroll_rifts(SimpleNamespace(**{**vars(game), key: value})))
        game.cur_level.cur_shop = object()
        self.assertFalse(can_reroll_rifts(game))


@unittest.skipUnless(os.environ.get("RIFTNET_GAME_DIR"), "set RIFTNET_GAME_DIR for engine integration tests")
class RerollEngineTests(unittest.TestCase):
    def test_reroll_replaces_bound_rifts_and_opens_a_fresh_choice(self):
        env = RiftEnv(portal_info=True, auto_preview=True, rift_choice=True, rift_reroll=True,
                      full_info=True, build_choice=True, pin_unit_hashes=True, shaping=True, until_realm=None)
        self.addCleanup(env.close)
        obs, info = env.reset(seed=100003)
        self.assertEqual(obs["rift_rerolls"].tolist(), [0])
        self.assertFalse(info["action_mask"][REROLL_RIFTS])
        game, engine = env.session.game, env.session.engine
        level = game.cur_level
        with env.session.scope():
            for unit in tuple(level.units):
                if engine.Level.are_hostile(game.p1, unit):
                    level.remove_obj(unit)
            for prop in tuple(level.props):
                if isinstance(prop, engine.Level.Portal):
                    prop.unlock()
            game.check_triggers()
            game.rift_rerolls = 2
            game.p1.xp += 5
            preview_open_rifts(game, engine.Level, env._previewed)
        env._open_shop()
        env._choosing_rift = True
        env._update_mask()
        self.assertFalse(env.action_masks()[REROLL_RIFTS])
        _, _, _, _, info = env.step(SHOP_DONE)
        self.assertTrue(info["action_mask"][REROLL_RIFTS])
        x, y = open_rifts(game, engine)[0]
        _, _, _, _, info = env.step(action_slot(Action("choose_rift", x, y)))
        self.assertEqual(env._chosen_rift, (x, y))
        self.assertTrue(info["action_mask"][REROLL_RIFTS])
        old_portals = set(env._previewed)
        before = info
        obs, reward, done, truncated, info = env.step(REROLL_RIFTS)
        self.assertEqual((reward, done, truncated), (0, False, False))
        self.assertEqual((info["turn"], info["steps"]), (before["turn"], before["steps"]))
        self.assertIsNone(env._chosen_rift)
        self.assertEqual(obs["rift_rerolls"].tolist(), [1])
        self.assertEqual((info["rift_rerolls"], info["reroll_available_realms"], info["rerolled_realms"]), (1, 1, 1))
        self.assertTrue(old_portals.isdisjoint(env._previewed))
        rifts = open_rifts(game, engine)
        self.assertGreaterEqual(len(rifts), 2)
        self.assertEqual(len(obs["rift_previews"]), len(rifts))
        self.assertEqual(set(np.flatnonzero(info["action_mask"])),
                         {REROLL_RIFTS, *(action_slot(Action("choose_rift", x, y)) for x, y in rifts)})
        for x, y in rifts:
            self.assertEqual(obs["portals"][2, y, x], 1)
            self.assertIsNotNone(level.tiles[x][y].prop.next_level)
        obs, _, _, _, info = env.step(REROLL_RIFTS)
        self.assertEqual(obs["rift_rerolls"].tolist(), [0])
        self.assertFalse(info["action_mask"][REROLL_RIFTS])
        self.assertEqual((info["rift_rerolls"], info["reroll_available_realms"], info["rerolled_realms"]), (2, 1, 1))

