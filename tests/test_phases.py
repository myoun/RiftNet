import importlib
import os
import random
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from riftnet import baseline
from riftnet.adapter import (
    DEPLOY_OFFSET, EQUIPMENT_OFFSET, MOVES, PASS_SLOT, RIFT_OFFSET, SHOP_DONE, SHOP_OFFSET, UPGRADE_OFFSET,
    Action, action_slot, craft_components, open_rifts, shop_items,
)
from riftnet.env import RiftEnv, observation_space
from riftnet.policies import explorer
from riftnet.ppo import Config, PRIOR_SCALE, SpatialPolicy, _entropy_bonus, build, load, load_into


@unittest.skipUnless(os.environ.get("RIFTNET_GAME_DIR"), "set RIFTNET_GAME_DIR for engine integration tests")
class PhaseTests(unittest.TestCase):
    def make_env(self, **kwargs):
        env = RiftEnv(max_steps=200, **kwargs)
        self.addCleanup(env.close)
        return env

    def test_reset_shop_mask_purchase_and_done(self):
        env = self.make_env(build_choice=True, auto_spend=True, shaping=True)
        original_reset = env.session.reset

        def funded_reset(seed):
            original_reset(seed)
            env.session.game.p1.xp = 5

        with patch.object(env.session, "reset", funded_reset):
            obs, info = env.reset(seed=4)
        game = env.session.game
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(obs["shop_state"][0], 1)
        expected = {slot for slot, item in shop_items(game) if game.can_shop(item)} | {SHOP_DONE}
        self.assertEqual(set(np.flatnonzero(info["action_mask"])), expected)
        slot = SHOP_OFFSET + next(i for i, spell in enumerate(game.all_player_spells) if spell.name == "Wolf")
        cost = game.get_upgrade_cost(game.all_player_spells[slot - SHOP_OFFSET])
        turn = info["turn"]
        obs, reward, terminated, truncated, info = env.step(slot)
        self.assertEqual((reward, terminated, truncated, info["steps"], info["turn"]), (0, False, False, 0, turn))
        self.assertEqual(game.p1.xp, 5 - cost)
        self.assertEqual(info["spells_bought"], 1)
        self.assertTrue(info["shop_off_prior"])
        self.assertIn("Wolf", [spell.name for spell in game.p1.spells])
        self.assertTrue(info["action_mask"][UPGRADE_OFFSET:EQUIPMENT_OFFSET].any())
        obs, reward, _, _, info = env.step(SHOP_DONE)
        self.assertEqual((obs["shop_state"][0], reward, info["steps"]), (0, 0, 0))
        self.assertTrue(info["action_mask"][PASS_SLOT])

    def test_greedy_shop_prior(self):
        env = self.make_env(build_choice=True, build=("Wolf", "Magic Missile"), prior_rule="greedy")
        env.reset(seed=4)
        game = env.session.game
        game.p1.xp = 10
        wolf_slot = next(slot for slot, spell in shop_items(game) if spell.name == "Wolf")
        env._open_shop()
        env._update_mask()
        self.assertEqual(env._shop_prior_slot, wolf_slot)
        _, _, _, _, info = env.step(wolf_slot)
        self.assertFalse(info["shop_off_prior"])

        catalog = dict(shop_items(game))
        upgrades = [slot for slot in catalog if UPGRADE_OFFSET <= slot < EQUIPMENT_OFFSET]
        items = [slot for slot in catalog if slot >= EQUIPMENT_OFFSET]
        expected_upgrade = min(upgrades, key=lambda slot: (game.get_upgrade_cost(catalog[slot]), slot))
        expected_item = max(items, key=lambda slot: sum(amount for _, amount in catalog[slot].recipe))
        # Control availability independently of game balance and component drops.
        for available, expected in ((upgrades, expected_upgrade), (items + upgrades, expected_item),
                                    ([], SHOP_DONE)):
            with self.subTest(expected=expected), patch.object(
                game, "can_shop", side_effect=lambda item: any(item is catalog[slot] for slot in available)
            ):
                env._shop_signature = None
                env._refresh_shop()
                prior = env._shop_features[:, -1]
                self.assertEqual(np.flatnonzero(prior).tolist(), [expected - SHOP_OFFSET])
                self.assertAlmostEqual(prior[expected - SHOP_OFFSET], 2 / 3 if expected == SHOP_DONE else 1)

    def test_craft_uses_gui_tag_accounting_and_equips(self):
        env = self.make_env(build_choice=True)
        obs, _ = env.reset(seed=0)
        self.assertEqual(obs["shop_state"][0], 0)
        game, engine = env.session.game, env.session.engine
        with env.session.scope():
            components = importlib.import_module("Components")
            for component in (components.BurningEmber(), components.ElementalIce(),
                              components.Wildflower(), components.Drakentooth()):
                game.p1.add_component(component)
        before = list(game.p1.components)
        expected = {EQUIPMENT_OFFSET + i for i, item in enumerate(game.all_player_items)
                    if game.can_craft_equipment(item)}
        env._open_shop()
        env._update_mask()
        self.assertEqual(set(np.flatnonzero(env.action_masks()[EQUIPMENT_OFFSET:SHOP_DONE]) + EQUIPMENT_OFFSET),
                         expected)
        item_slot = min(expected, key=lambda slot: (not any(tag is engine.Level.Tags.Any for tag, _
                                                           in game.all_player_items[slot - EQUIPMENT_OFFSET].recipe), slot))
        item = game.all_player_items[item_slot - EQUIPMENT_OFFSET]
        chosen = craft_components(game, engine, item)
        remaining = [tag for tag, amount in item.recipe for _ in range(amount)]
        for component in chosen:
            for tag in component.tags:
                if tag in remaining:
                    remaining.remove(tag)
                elif engine.Level.Tags.Any in remaining:
                    remaining.remove(engine.Level.Tags.Any)
        self.assertEqual(remaining, [])
        obs, reward, _, _, info = env.step(item_slot)
        self.assertEqual(game.p1.components, [component for component in before if component not in chosen])
        self.assertEqual((game.p1.equipment[-1].name, reward, info["equipment_crafted"]), (item.name, 0, 1))
        self.assertTrue(env.observation_space.contains(obs))

    def test_rift_phase_choice_is_binding_and_targets_distance(self):
        env = self.make_env(rift_choice=True, auto_preview=True, portal_info=True, distance_maps=True,
                            auto_spend=True, shaping=True, until_realm=None)
        obs, info = env.reset(seed=100003)
        game, engine = env.session.game, env.session.engine
        rng = random.Random(1)
        while not game.level_cleared:
            slot = explorer(env.session, tuple(np.flatnonzero(info["action_mask"])), rng)
            obs, _, terminated, truncated, info = env.step(slot)
            self.assertFalse(terminated or truncated)
        rifts = open_rifts(game, engine)
        self.assertGreaterEqual(len(rifts), 2)
        self.assertEqual(obs["rift_choice"][0], 1)
        self.assertEqual(set(np.flatnonzero(info["action_mask"])),
                         {action_slot(Action("choose_rift", *rift)) for rift in rifts})
        x, y = rifts[0]
        steps, turn = info["steps"], info["turn"]
        obs, reward, _, _, info = env.step(action_slot(Action("choose_rift", x, y)))
        self.assertEqual((info["steps"], info["turn"], reward, info["rift_choices"]), (steps, turn, 0, 1))
        np.testing.assert_allclose(obs["rift_choice"], [0, (x + 1) / 18, (y + 1) / 18])
        self.assertEqual(np.argwhere(obs["distance"][1] == 0).tolist(), [[y, x]])
        other_x, other_y = rifts[1]
        level = game.cur_level
        with env.session.scope():
            for index, (dx, dy) in enumerate(MOVES):
                px, py = other_x - dx, other_y - dy
                if level.can_stand(px, py, game.p1):
                    level.act_move(game.p1, px, py, teleport=True)
                    if game.cur_level.can_move(game.p1, other_x, other_y):
                        break
            else:
                self.fail("no walkable neighbor of unchosen rift")
            level.tiles[other_x][other_y].prop.on_player_enter(game.p1)
            self.assertIsNone(level.cur_portal)
        env._update_mask()
        self.assertFalse(env.action_masks()[index])

    def test_chokepoint_unchosen_rift_stays_passable(self):
        env = self.make_env(rift_choice=True, auto_preview=True, portal_info=True, distance_maps=True,
                            auto_spend=True, shaping=True, until_realm=None)
        obs, info = env.reset(seed=100003)
        game, engine = env.session.game, env.session.engine
        rng = random.Random(1)
        while not game.level_cleared:
            slot = explorer(env.session, tuple(np.flatnonzero(info["action_mask"])), rng)
            obs, _, terminated, truncated, info = env.step(slot)
            self.assertFalse(terminated or truncated)
        rifts = open_rifts(game, engine)
        self.assertGreaterEqual(len(rifts), 2)
        chosen, other = next(
            (a, b) for a in rifts for b in rifts
            if max(abs(a[0] - b[0]), abs(a[1] - b[1])) >= 2
        )
        obs, _, _, _, info = env.step(action_slot(Action("choose_rift", *chosen)))
        level = game.cur_level
        ox, oy = other
        with env.session.scope():
            for tx in range(level.width):
                for ty in range(level.height):
                    if not level.tiles[tx][ty].is_floor():
                        level.make_floor(tx, ty)
            px, py = next(
                (ox - dx, oy - dy) for dx, dy in MOVES
                if 0 <= ox - dx < level.width and 0 <= oy - dy < level.height
                and (ox - dx, oy - dy) not in rifts
                and level.tiles[ox - dx][oy - dy].unit is None
                and max(abs(ox - dx - chosen[0]), abs(oy - dy - chosen[1])) >= 2
            )
            move_to_other = MOVES.index((ox - px, oy - py))
            sx, sy = next(
                (ox + dx, oy + dy) for dx, dy in MOVES
                if 0 <= ox + dx < level.width and 0 <= oy + dy < level.height
                and (ox + dx, oy + dy) not in rifts
                and level.tiles[ox + dx][oy + dy].unit is None
                and max(abs(ox + dx - px), abs(oy + dy - py)) >= 2
            )
            back_to_other = MOVES.index((ox - sx, oy - sy))
            level.act_move(game.p1, px, py, teleport=True)
        env._update_mask()
        self.assertFalse(env.action_masks()[move_to_other])
        with env.session.scope():
            for dx, dy in MOVES:
                nx, ny = px + dx, py + dy
                if 0 <= nx < level.width and 0 <= ny < level.height and (nx, ny) != other:
                    level.make_wall(nx, ny)
        env._update_mask()
        self.assertTrue(env.action_masks()[move_to_other])
        obs, _, terminated, truncated, info = env.step(move_to_other)
        self.assertFalse(terminated or truncated)
        self.assertEqual((game.p1.x, game.p1.y), other)
        self.assertFalse(game.deploying)
        self.assertIsNone(level.cur_portal)
        step_past = MOVES.index((sx - ox, sy - oy))
        self.assertTrue(info["action_mask"][step_past])
        obs, _, terminated, truncated, info = env.step(step_past)
        self.assertFalse(terminated or truncated)
        self.assertEqual((game.p1.x, game.p1.y), (sx, sy))
        self.assertFalse(info["action_mask"][back_to_other])
        while not game.deploying:
            slot = explorer(env.session, tuple(np.flatnonzero(info["action_mask"])), rng,
                            chosen_rift=env._chosen_rift)
            obs, _, terminated, truncated, info = env.step(slot)
            self.assertFalse(terminated or truncated)
        self.assertEqual((level.cur_portal.x, level.cur_portal.y), chosen)

    def test_clear_and_deploy_open_shop_in_combined_mode(self):
        env = self.make_env(build_choice=True, rift_choice=True, auto_preview=True, portal_info=True,
                            until_realm=None, auto_spend=True)
        obs, info = env.reset(seed=100003)
        game = env.session.game
        self.assertEqual(obs["shop_state"][0], 0)
        game.p1.xp = 5
        rng = random.Random(1)
        while not game.level_cleared:
            slot = explorer(env.session, tuple(np.flatnonzero(info["action_mask"])), rng)
            obs, _, terminated, truncated, info = env.step(slot)
            self.assertFalse(terminated or truncated)
            self.assertFalse(info["spells_bought"])
        self.assertEqual(obs["shop_state"][0], 1)
        self.assertEqual(obs["rift_choice"][0], 0)
        obs, _, _, _, info = env.step(SHOP_DONE)
        self.assertEqual(obs["rift_choice"][0], 1)
        slot = int(np.flatnonzero(info["action_mask"])[0])
        obs, _, _, _, info = env.step(slot)
        while not game.deploying:
            slot = explorer(env.session, tuple(np.flatnonzero(info["action_mask"])), rng,
                            chosen_rift=env._chosen_rift)
            obs, _, terminated, truncated, info = env.step(slot)
            self.assertFalse(terminated or truncated)
        slot = next(slot for slot in np.flatnonzero(info["action_mask"]) if slot >= DEPLOY_OFFSET)
        obs, _, terminated, truncated, info = env.step(slot)
        self.assertFalse(terminated or truncated)
        self.assertEqual(info["realm"], 2)
        self.assertEqual(obs["shop_state"][0], 1)
        self.assertTrue(info["action_mask"][SHOP_DONE])
        self.assertEqual(obs["rift_choice"].tolist(), [0, 0, 0])

    def test_random_legal_actions_with_both_flags(self):
        env = self.make_env(build_choice=True, rift_choice=True, auto_preview=True, portal_info=True,
                            monster_info=True, distance_maps=True, until_realm=None, auto_spend=True)
        rng = random.Random(93)
        obs, info = env.reset(seed=100003)
        for step in range(400):
            self.assertTrue(env.observation_space.contains(obs))
            slot = rng.choice(np.flatnonzero(info["action_mask"]))
            obs, _, terminated, truncated, info = env.step(slot)
            if terminated or truncated:
                obs, info = env.reset(seed=100004 + step)


class PhaseGrowthTests(unittest.TestCase):
    def test_growth_keeps_board_logits_and_values_bit_identical(self):
        torch.manual_seed(10)
        common = dict(width=8, depth=1, monster_info=True, portal_info=True, distance=True)
        original = SpatialPolicy(**common)
        with torch.no_grad():
            for rift, shop in ((True, False), (False, True), (True, True)):
                with self.subTest(rift=rift, shop=shop):
                    space = observation_space(distance_maps=True, monster_info=True, portal_info=True,
                                              rift_choice=rift, build_choice=shop)
                    obs = {key: torch.as_tensor(box.sample())[None] for key, box in space.items()}
                    model = SpatialPolicy(**common, rift_choice=rift, build_choice=shop)
                    load_into(model, original.state_dict())
                    old_logits, old_value = original(obs)
                    new_logits, new_value = model(obs)
                    self.assertTrue(torch.equal(old_logits, new_logits[:, :RIFT_OFFSET]))
                    self.assertTrue(torch.equal(old_value, new_value))
                    if rift:
                        self.assertEqual(new_logits[:, RIFT_OFFSET:SHOP_OFFSET].count_nonzero(), 0)
                    if shop:
                        self.assertTrue(torch.equal(new_logits[:, SHOP_OFFSET:], PRIOR_SCALE * obs["shop_items"][..., -1]))


if __name__ == "__main__":
    unittest.main()


class ShopPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Path("artifacts").mkdir(exist_ok=True)

    def test_checkpoint_and_baseline_restore_shop_options(self):
        config = Config(width=8, build_choice=True, prior_scale=8, prior_rule="greedy", prior_build="summoner")
        model = build(asdict(config))
        with TemporaryDirectory(dir=Path("artifacts")) as directory:
            path = Path(directory) / "model.pt"
            torch.save({"config": asdict(config), "model": model.state_dict()}, path)
            with patch("riftnet.env.RiftEnv") as make_env, patch.object(baseline, "_env"), patch.object(
                baseline, "_model"
            ), patch.object(baseline, "_comparison_env"), patch("torch.set_num_threads"):
                baseline._init_worker("game_dir", 200, str(path))
                self.assertEqual(baseline._model.prior_scale, 8)
                self.assertEqual(make_env.call_args.kwargs["prior_rule"], "greedy")
                self.assertTrue(make_env.call_args.kwargs["build_choice"])
                spec = observation_space(build_choice=True, distance_maps=True, monster_info=False, portal_info=False)
                obs = {k: torch.from_numpy(v[None]) for k, v in spec.sample().items()}
                with torch.no_grad():
                    logits, _ = baseline._model(obs)
                self.assertTrue(torch.equal(logits[:, SHOP_OFFSET:], 8 * obs["shop_items"][..., -1]))

    def test_legacy_checkpoint_outputs(self):
        config = {"width": 8, "build_choice": True}
        reference = SpatialPolicy(width=8, build_choice=True, prior_scale=PRIOR_SCALE).eval()
        spec = observation_space(build_choice=True, distance_maps=False, monster_info=False, portal_info=False)
        obs = {k: torch.from_numpy(v[None]) for k, v in spec.sample().items()}
        with TemporaryDirectory(dir=Path("artifacts")) as directory:
            path = Path(directory) / "legacy.pt"
            torch.save({"config": config, "model": reference.state_dict()}, path)
            restored = load(path)
            self.assertEqual(restored.prior_rule, "list")
            with torch.no_grad():
                for actual, expected in zip(restored(obs), reference(obs)):
                    self.assertTrue(torch.equal(actual, expected))

    def test_entropy_bonus_weights_each_sample(self):
        entropy = torch.tensor([2.0, 3.0, 4.0], requires_grad=True)
        shop = torch.tensor([True, False, False])
        bonus = _entropy_bonus(entropy, 0.01, 0.05, shop)
        self.assertAlmostEqual(bonus.item(), (2 * 0.05 + 7 * 0.01) / 3)
        bonus.backward()
        torch.testing.assert_close(entropy.grad, torch.tensor([0.05, 0.01, 0.01]) / 3)
        self.assertTrue(torch.equal(_entropy_bonus(entropy, 0.01, None, shop), entropy.mean() * 0.01))
