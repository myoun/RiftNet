import unittest

import numpy as np

from riftnet.env import RiftEnv
from riftnet.full_info import ABILITY_FEATURES, ABILITY_SIZE, STATUS, identity, object_id


class FullInfoTest(unittest.TestCase):
    def test_board_hud_inventory_and_spell_details(self):
        with_env = RiftEnv(full_info=True)
        self.addCleanup(with_env.close)
        with_env.reset(seed=1)
        session = with_env.session
        game, engine = session.game, session.engine
        player = game.p1
        level = game.cur_level
        unit = next(unit for unit in level.units if unit is not player)
        x, y = unit.x, unit.y
        spell = unit.spells[0]
        with session.scope():
            from CommonContent import SimpleSummon
            from Components import BurningEmber
            from Monsters import Goblin
            from Spells import LifedrainDebuff, LifedrainSpell

            class PoisonCloud(engine.Level.Cloud):
                name = "Poison Cloud"
                duration = 6
                damage = 20

            unit.apply_buff(LifedrainDebuff(LifedrainSpell()), 15)
            cx, cy = next((tile.x, tile.y) for tile in level.iter_tiles() if tile.can_walk and not tile.cloud)
            cloud = PoisonCloud()
            cloud.owner = player
            level.add_obj(cloud, cx, cy)
            spell.cool_down = 3
            spell.pay_costs()
            summon = SimpleSummon(Goblin, num_summons=2)
            unit.spells.insert(1, summon)
            component = BurningEmber()
            player.add_component(component)
            upgrade = player.spells[0].spell_upgrades[0]
            game.buy_upgrade(upgrade, free=True)
            level.turn_no = 12

        obs = with_env._observation()
        self.assertTrue(with_env.observation_space.contains(obs))
        drain_index = next(i * 2 for i, aliases in enumerate(STATUS) if "lifedrain" in aliases)
        self.assertAlmostEqual(float(obs["status"][drain_index, y, x]), 0.5)
        self.assertAlmostEqual(float(obs["status"][drain_index + 1, y, x]), 0.125)
        self.assertIn(identity("Lifedrain"), obs["buff_ids"][:, y, x])
        self.assertEqual(obs["detail_ids"][2, cy, cx], object_id(cloud))
        np.testing.assert_allclose(obs["clouds"][:, cy, cx], [0.2, 0.1], atol=0.0001)
        self.assertAlmostEqual(float(obs["abilities"][ABILITY_FEATURES.index("remaining"), y, x]), 0.1, places=3)
        self.assertEqual(obs["ability_ids"][0, y, x], object_id(spell))
        self.assertEqual(obs["summon_ids"][1, y, x], object_id(summon.example_monster))
        count_channel = ABILITY_SIZE + ABILITY_FEATURES.index("summon_count")
        self.assertAlmostEqual(float(obs["abilities"][count_channel, y, x]), 0.1, places=3)
        self.assertIn(object_id(component), obs["inventory_ids"])
        self.assertIn(object_id(upgrade), obs["spell_upgrades"][0])
        self.assertGreater(obs["component_tags"].sum(), 0)
        self.assertGreater(obs["player_detail"][-2], 0)
        self.assertGreater(obs["spell_detail"][0, ABILITY_FEATURES.index("max_charges")], 0)
        self.assertEqual(obs["detail_ids"][0, player.y, player.x], object_id(player))

        unit.cool_downs[spell] = 2
        later = with_env._observation()
        remaining = ABILITY_FEATURES.index("remaining")
        self.assertAlmostEqual(float(later["abilities"][remaining, y, x]), 2 / 30, places=3)
        spell.range = 9
        changed = with_env._observation()
        reach = ABILITY_FEATURES.index("range")
        self.assertGreater(changed["abilities"][reach, y, x], later["abilities"][reach, y, x])

    def test_growth_preserves_old_outputs_with_nonzero_inputs(self):
        import torch
        from riftnet.ppo import as_tensors, build, load_into

        torch.set_num_threads(1)
        config = {"width": 8, "distance_maps": True, "monster_info": True, "portal_info": True,
                  "rift_choice": True, "build_choice": True, "prior_mix": 0.5, "shop_gamma": 0.999}
        old = build(config)
        new = build({**config, "full_info": True})
        load_into(new, old.state_dict())
        env = RiftEnv(distance_maps=True, monster_info=True, portal_info=True, rift_choice=True,
                      auto_preview=True, build_choice=True, prior_mix=0.5, full_info=True)
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=42)
        tensors = {key: value.unsqueeze(0) for key, value in as_tensors(obs, "cpu").items()}
        rng = np.random.default_rng(39)
        for key in set(new.obs_keys) - set(old.obs_keys):
            field = env.observation_space[key]
            if np.issubdtype(field.dtype, np.integer):
                array = rng.integers(0, int(field.high.flat[0]) + 1, field.shape, dtype=field.dtype)
            else:
                array = rng.uniform(float(field.low.flat[0]), 1, field.shape).astype(field.dtype)
            tensors[key] = torch.from_numpy(array).unsqueeze(0)
        with torch.no_grad():
            before = old({key: tensors[key] for key in old.obs_keys}, include_long=True)
            after = new(tensors, include_long=True)
        for first, second in zip(before, after):
            self.assertEqual(first.numpy().tobytes(), second.numpy().tobytes())
