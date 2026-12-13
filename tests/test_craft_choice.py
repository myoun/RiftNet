import importlib
import unittest

import numpy as np

from riftnet.adapter import (
    COMPONENT_SLOTS, CRAFT_CANCEL, CRAFT_OFFSET, SHOP_DONE, action_slot, component_requirements,
    decode, shop_items,
)
from riftnet.env import RiftEnv, observation_space
from riftnet.full_info import object_id, observe_craft, tag_indices
from riftnet.install import discover


class CraftChoiceTests(unittest.TestCase):
    def test_slot_round_trip(self):
        for slot in range(CRAFT_OFFSET, CRAFT_CANCEL + 1):
            self.assertEqual(action_slot(decode(slot)), slot)

    def test_component_observation_keeps_duplicate_slots_beyond_inventory_limit(self):
        with RiftEnv(craft_choice=True) as env:
            env.reset(seed=5)
            game, engine = env.session.game, env.session.engine
            with env.session.scope():
                for _ in range(49):
                    component = engine.Level.Component()
                    component.name = "Extra Component"
                    component.tags = [engine.Level.Tags.Fire]
                    game.p1.add_component(component)
                obs = observe_craft(game, engine)
                self.assertEqual(np.count_nonzero(obs["craft_ids"]), 49)
                game.p1.components.extend([component] * COMPONENT_SLOTS)
                with self.assertRaisesRegex(ValueError, "exceeds"):
                    observe_craft(game, engine)

    def test_grown_model_preserves_old_outputs_and_scores_component_prior(self):
        import torch
        from riftnet.ppo import SpatialPolicy, load_into

        old = SpatialPolicy(width=8, depth=1, build_choice=True)
        grown = SpatialPolicy(width=8, depth=1, craft_choice=True)
        load_into(grown, old.state_dict())
        space = observation_space(distance_maps=False, monster_info=False, portal_info=False,
                                  build_choice=True, craft_choice=True)
        inputs = {key: torch.zeros((1, *field.shape), dtype=torch.from_numpy(np.empty(0, field.dtype)).dtype)
                  for key, field in space.spaces.items()}
        inputs["craft_prior"][0, 4] = 1
        with torch.no_grad():
            old_logits, old_value = old(inputs)
            logits, value = grown(inputs)
        self.assertTrue(torch.equal(logits[:, :old_logits.size(1)], old_logits))
        self.assertTrue(torch.equal(value, old_value))
        self.assertEqual(logits.size(1), CRAFT_CANCEL + 1)
        self.assertEqual(logits[0, CRAFT_OFFSET:CRAFT_CANCEL].argmax().item(), 4)
        self.assertTrue(grown.craft_prior.requires_grad)

    def test_real_engine_selection_cancel_and_completion_in_both_shop_modes(self):
        installation = discover()
        for anytime in (False, True):
            with self.subTest(anytime=anytime), RiftEnv(
                installation.path, full_info=True, shop_anytime=anytime, craft_choice=True
            ) as env:
                env.reset(seed=3)
                with env.session.scope():
                    game, engine = env.session.game, env.session.engine
                    tags = engine.Level.Tags
                    components = importlib.import_module("Components")
                    target_slot, target = next((slot, item) for slot, item in shop_items(game)
                                               if decode(slot).kind == "craft"
                                               and tags.Translocation in item.tags
                                               and len(component_requirements(item)) >= 2)
                    # A real Journeystone produces a conditional equipment effect.
                    requirements = component_requirements(target)
                    required = requirements[0]
                    # Give the catalog test item a recipe with overlapping and wildcard picks.
                    target.recipe = [(tags.Translocation, 1), (tags.Any, 1)]
                    ordinary = engine.Level.Component()
                    ordinary.name, ordinary.tags = "A Plain Stone", [tags.Translocation]
                    effect = components.Journeystone()
                    extra = engine.Level.Component()
                    extra.name, extra.tags = "Z Extra Stone", [required]
                    for item in (ordinary, effect, extra):
                        game.p1.add_component(item)
                    initial = list(game.p1.components)
                    effect_slot = CRAFT_OFFSET + initial.index(effect)
                    env._open_shop()
                    env._shop_signature = None
                    env._update_mask()
                turn = game.cur_level.turn_no
                obs, reward, _, _, info = env.step(target_slot)
                self.assertTrue(env.observation_space.contains(obs))
                self.assertEqual(obs["craft_ids"][0], object_id(target))
                self.assertEqual(obs["craft_prior"][initial.index(ordinary)], 1)
                self.assertEqual(obs["craft_components"][:, -1].sum(), 3)
                self.assertFalse(info["action_mask"][SHOP_DONE])
                self.assertEqual(reward, 0)
                obs, reward, _, _, info = env.step(effect_slot)
                self.assertEqual(obs["craft_components"][initial.index(effect), -2], 1)
                self.assertEqual(obs["craft_target"][2, tag_indices(tags)[tags.Any]], 1)
                self.assertFalse(info["action_mask"][effect_slot])
                self.assertEqual(info["turn"], turn)
                obs, _, _, _, info = env.step(CRAFT_CANCEL)
                self.assertEqual(game.p1.components, initial)
                self.assertEqual(info["craft_cancels"], 1)
                self.assertEqual(info["equipment_crafted"], 0)
                self.assertEqual(obs["craft_ids"][0], 0)
                env.step(target_slot)
                env.step(effect_slot)
                obs, reward, _, _, info = env.step(CRAFT_OFFSET + initial.index(extra))
                self.assertEqual(reward, 0)
                self.assertEqual(info["turn"], turn)
                self.assertEqual(game.p1.components, [ordinary])
                equipped = next(item for item in game.p1.equipment if item.name == target.name)
                self.assertGreaterEqual(equipped.tag_bonuses[tags.Translocation]["range"], 6)
                self.assertEqual(info["equipment_crafted"], 1)
                self.assertEqual(info["component_picks"], 2)
                self.assertEqual(info["crafts_off_rule"], 1)
                self.assertEqual(info["component_effects"], 1)
                self.assertFalse(np.any(info["action_mask"][CRAFT_OFFSET:]))


if __name__ == "__main__":
    unittest.main()

