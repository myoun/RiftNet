"""Regression tests for anytime shopping, shrine choices, and practice."""
import importlib
import os
import unittest

import numpy as np
import torch

from riftnet.adapter import Action, PASS_SLOT, SHOP_DONE, SHOP_OFFSET, UPGRADE_OFFSET, action_slot, decode, shop_item, shop_items
from riftnet.baseline import _RealmPickups
from riftnet.env import RiftEnv
from riftnet.full_info import object_id
from riftnet.ppo import SpatialPolicy, as_tensors, load_into


@unittest.skipUnless(os.environ.get("RIFTNET_GAME_DIR"), "set RIFTNET_GAME_DIR for engine integration tests")
class Step9Tests(unittest.TestCase):
    def env(self, **options):
        env = RiftEnv(**options)
        self.addCleanup(env.close)
        observation, info = env.reset(seed=42)
        return env, observation, info

    def test_combat_and_deployment_buys_are_free_but_count_as_steps(self):
        env, _, info = self.env(shop_anytime=True, auto_spend=True, max_steps=2)
        game = env.session.game
        game.p1.xp = 10
        env._update_mask()
        mask = env.action_masks()
        self.assertTrue(mask[PASS_SLOT])
        self.assertEqual(len(mask), SHOP_DONE)
        slot = next(slot for slot, item in shop_items(game) if item.name == "Wolf")
        _, reward, ended, truncated, result = env.step(slot)
        self.assertEqual((reward, ended, truncated, result["turn"], result["steps"]),
                         (0, False, False, info["turn"], 1))
        game.next_level = game.cur_level
        game.deploying = True
        env._update_mask()
        mask = env.action_masks()
        self.assertTrue(mask[UPGRADE_OFFSET:].any())
        upgrade = UPGRADE_OFFSET + int(np.flatnonzero(mask[UPGRADE_OFFSET:])[0])
        _, _, _, truncated, result = env.step(upgrade)
        self.assertEqual((truncated, result["steps"], result["turn"]), (True, 2, info["turn"]))
        self.assertEqual(result["upgrades_bought"], 1)

    def test_shrine_stage_back_and_purchase(self):
        env, _, _ = self.env(shop_anytime=True, shrines=True)
        game, Level = env.session.game, env.session.engine.Level
        with env.session.scope():
            rewards = importlib.import_module("LevelRewards")
            components = importlib.import_module("Components")
            shrine = rewards.OfferingShrine()
            game.p1.add_component(components.BurningEmber())
            level, player = game.cur_level, game.p1
            self.assertIsNone(level.tiles[player.x][player.y].prop)
            level.add_prop(shrine, player.x, player.y)
        env._update_mask()
        observation = env._observation()
        self.assertEqual(observation["shrine_tiles"][0, player.y, player.x], object_id(shrine))
        self.assertTrue(env.observation_space.contains(observation))
        observation, _, _, _, info = env.step(action_slot(Action("shrine_open")))
        turn = info["turn"]
        self.assertFalse(info["action_mask"][PASS_SLOT])
        self.assertEqual(observation["shrine_items"][0, 0], object_id(player.components[0]))
        pick = action_slot(Action("shrine_pick"))
        observation, *_ = env.step(pick)
        self.assertEqual(observation["shrine_menu"][1], 2)
        observation, *_ = env.step(action_slot(Action("shrine_back")))
        self.assertEqual(observation["shrine_menu"][1], 1)
        env.step(pick)
        observation, _, _, _, info = env.step(pick)
        self.assertFalse(observation["shrine_menu"].any())
        self.assertEqual((info["shrine_visits"], info["shrine_purchases"], info["turn"]), (1, 1, turn))
        self.assertFalse(player.components)
        self.assertIsNone(level.tiles[player.x][player.y].prop)
        self.assertIsNone(level.cur_shop)

    def test_reformation_refunds_sp_and_leaves_catalog_slots_stable(self):
        env, _, _ = self.env(shop_anytime=True, shrines=True)
        game = env.session.game
        with env.session.scope():
            rewards = importlib.import_module("LevelRewards")
            level, player = game.cur_level, game.p1
            shrine = rewards.ReformationShop()
            level.add_prop(shrine, player.x, player.y)
        spell = player.spells[0]
        slot = next(slot for slot, item in shop_items(game) if item is spell)
        next_item = shop_item(game, decode(slot + 1))
        env._update_mask()
        env.step(action_slot(Action("shrine_open")))
        _, _, _, _, info = env.step(action_slot(Action("shrine_pick")))
        self.assertEqual(info["shrine_purchases"], 1)
        self.assertGreater(info["sp"], 0)
        self.assertFalse(player.spells)
        self.assertIsNone(shop_item(game, decode(slot)))
        self.assertIs(shop_item(game, decode(slot + 1)), next_item)
        self.assertFalse(info["action_mask"][slot])

    def test_bonus_buys_expensive_spell_and_upgrade_without_spending_owned_sp(self):
        env, _, info = self.env(build_choice=True, bonus_practice=1)
        self.assertTrue(info["practice_episode"])
        self.assertEqual(info["sp"], 0)
        self.assertEqual(info["spells_bought"] + info["upgrades_bought"], 0)
        self.assertEqual([buy["kind"] for buy in info["bonus_buys"]], ["buy_spell", "buy_upgrade"])
        self.assertGreater(info["bonus_buys"][0]["level"], 1)

    def test_growth_preserves_board_odds_and_bounds_shop_mass(self):
        env, _, _ = self.env(shop_anytime=True, shrines=True)
        env.session.game.p1.xp = 5
        env._update_mask()
        observation = env._observation()
        old = SpatialPolicy(width=8, depth=1, build_choice=True)
        grown = SpatialPolicy(width=8, depth=1, shop_anytime=True, shrines=True)
        load_into(grown, old.state_dict())
        obs = as_tensors({key: value[None] for key, value in observation.items()}, "cpu")
        mask = torch.from_numpy(env.action_masks()[None])
        with torch.no_grad():
            phase_logits, _ = old(obs)
            anytime, _ = grown.distribution(obs, mask)
        keep = mask[0, :SHOP_OFFSET]
        board_logits = phase_logits[0, :SHOP_OFFSET][keep]
        conditional = anytime.probs[0, :SHOP_OFFSET][keep]
        torch.testing.assert_close(conditional / conditional.sum(), board_logits.softmax(0))
        probability = float(anytime.probs[0, SHOP_OFFSET:SHOP_DONE].sum())
        self.assertGreater(probability, 0.009)
        self.assertLess(probability, 0.049)

    def test_pickup_tracker_distinguishes_removal_from_collection(self):
        env, _, _ = self.env()
        game, Level = env.session.game, env.session.engine.Level
        level = game.cur_level
        tracker = _RealmPickups(level, Level)
        first, second = [prop for prop in level.props if isinstance(prop, Level.MemoryOrb)][:2]
        with env.session.scope():
            level.remove_prop(first)
            second.on_player_enter(game.p1)
        tracker.scan()
        self.assertEqual(tracker.present[first], "memory_orb")
        self.assertEqual(tracker.collected, {second})


if __name__ == "__main__":
    unittest.main()
