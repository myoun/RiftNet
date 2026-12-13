import unittest

import numpy as np

from riftnet.adapter import LEVEL_SIZE
from riftnet.env import RiftEnv
from riftnet.tactical import THREAT_COUNT_SCALE, THREAT_DAMAGE_SCALE, TacticalOverlay


class TacticalOverlayTest(unittest.TestCase):
    def test_matches_gui_rule_at_reset_and_after_a_decision(self):
        env = RiftEnv(full_info=True)
        self.addCleanup(env.close)
        for seed in (0, 7, 42, 103):
            with self.subTest(seed=seed):
                obs, info = env.reset(seed=seed)
                self.check_overlay(env, obs)
                action = int(info["action_mask"].nonzero()[0][0])
                obs, *_ = env.step(action)
                self.check_overlay(env, obs)

    def test_burst_uses_the_same_engine_footprint(self):
        env = RiftEnv(full_info=True)
        self.addCleanup(env.close)
        env.reset(seed=0)
        game, Level = env.session.game, env.session.engine.Level
        unit = next(u for u in game.cur_level.units if Level.are_hostile(game.p1, u))
        from CommonContent import SimpleBurst

        burst = SimpleBurst(150, 4)
        burst.caster = burst.owner = unit
        unit.spells.append(burst)
        env._observation_revision += 1
        self.check_overlay(env, env._observation())
        env._observation_revision += 1
        self.check_overlay(env, env._observation())

    def test_optimized_footprints_match_tile_predicates_on_generated_realms(self):
        env = RiftEnv(full_info=True, pin_unit_hashes=True)
        self.addCleanup(env.close)
        env.reset(seed=0)
        game, Level = env.session.game, env.session.engine.Level

        class ReferenceOverlay(TacticalOverlay):
            def _bounds(self, ability, method, Level):
                if method is self.leap:
                    return None, None
                return super()._bounds(ability, method, Level)

            def _breath_coverage(self, ability):
                return self._coverage(ability.can_threaten, None)

        with env.session.scope():
            from LevelGen import LevelGenerator
            from Monsters import BreathWeapon

            actual, reference = TacticalOverlay(), ReferenceOverlay()
            breath_types = set()
            leap_types = set()
            other_slow_paths = set()
            for depth, seed in ((5, 42), (8, 7), (8, 103), (12, 42), (16, 0), (20, 7)):
                with self.subTest(depth=depth, seed=seed):
                    level = LevelGenerator(depth, game=game, seed=seed).make_level()
                    origin = (level.start_pos.x, level.start_pos.y)
                    abilities = [ability for unit in level.units if Level.are_hostile(game.p1, unit)
                                 for ability in (*unit.spells, *unit.buffs)]
                    breaths = [ability for ability in abilities if isinstance(ability, BreathWeapon)]
                    self.assertTrue(breaths)
                    breath_types.update(type(ability) for ability in breaths)
                    for ability in abilities:
                        method = ability.can_threaten.__func__
                        if method is actual.leap:
                            leap_types.add(type(ability))
                        elif method is not Level.Buff.can_threaten and not isinstance(ability, BreathWeapon):
                            if actual._bounds(ability, method, Level)[1] is None:
                                other_slow_paths.add(type(ability))

                    for revision in range(2):
                        expected = reference.observe(level, game.p1, Level, revision, origin=origin)
                        caches = [ability.cached_breath_data for ability in breaths]
                        for ability in breaths:
                            ability.cached_breath_data = None
                        observed = actual.observe(level, game.p1, Level, revision, origin=origin)
                        np.testing.assert_array_equal(observed, expected)
                        for ability, cache in zip(breaths, caches):
                            new_cache = ability.cached_breath_data
                            self.assertEqual(new_cache, cache)
                            self.assertEqual(list(new_cache["options"]), list(cache["options"]))
                            ability.cached_breath_data = None
                        if revision == 0:
                            level.make_wall(*origin)
                            level.turn_no += 1

            self.assertGreaterEqual(len(breath_types), 5)
            self.assertTrue(leap_types)
            self.assertTrue(other_slow_paths)

    def test_los_matches_both_wall_modes_after_terrain_changes(self):
        env = RiftEnv(full_info=True)
        self.addCleanup(env.close)
        env.reset(seed=7)
        game, Level = env.session.game, env.session.engine.Level
        level = game.cur_level
        x, y = game.p1.x, game.p1.y
        overlay = env._tactical

        for set_terrain in (level.make_wall, level.make_floor):
            set_terrain(x, y)
            overlay.observe(level, game.p1, Level, env._observation_revision)
            for light_walls in (False, True):
                with self.subTest(terrain=set_terrain.__name__, light_walls=light_walls):
                    expected = [[level.can_see(x, y, col, row, light_walls)
                                 for col in range(LEVEL_SIZE)] for row in range(LEVEL_SIZE)]
                    np.testing.assert_array_equal(overlay._line_of_sight(level, x, y, light_walls), expected)

    def check_overlay(self, env, observation):
        level, player = env.session.game.cur_level, env.session.game.p1
        Level = env.session.engine.Level
        hostile = [unit for unit in level.units if Level.are_hostile(player, unit)]
        expected = np.zeros_like(observation["tactical"])
        for x in range(LEVEL_SIZE):
            for y in range(LEVEL_SIZE):
                expected[3, y, x] = level.can_see(player.x, player.y, x, y)
                tile = level.tiles[x][y]
                attackers = 0
                largest = 0
                for unit in hostile:
                    reaches = (x, y) == (unit.x, unit.y)
                    if tile.can_walk or tile.can_fly:
                        for ability in (*unit.spells, *unit.buffs):
                            if not ability.can_threaten(x, y):
                                continue
                            reaches = True
                            if hasattr(ability, "damage"):
                                damage = (ability.get_stat("damage") if isinstance(ability, Level.Spell)
                                          else ability.damage)
                                largest = max(largest, damage)
                    attackers += reaches
                expected[:3, y, x] = (bool(attackers), min(1, attackers / THREAT_COUNT_SCALE),
                                      min(1, largest / THREAT_DAMAGE_SCALE))
        np.testing.assert_array_equal(observation["tactical"], expected)
        np.testing.assert_array_equal(env._observation()["tactical"], expected)
