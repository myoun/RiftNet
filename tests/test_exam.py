import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from riftnet import baseline
from riftnet.adapter import ABORT_DEPLOY, DEPLOY_OFFSET, PASS_SLOT, Action
from riftnet.snapshots import restore_entry, snapshot_entry
from riftnet.env import RiftEnv
from riftnet.exam import _paired_metric, play_arm
from riftnet.exam_bank import BANK_VERSION, load_manifest, write_json
from riftnet.exam_items import ExamEvents, add_item, catalog, matches
from riftnet.install import discover


class ExamStatisticsTests(unittest.TestCase):
    def test_paired_metric_clusters_repeats_and_reports_support(self):
        result = _paired_metric([(1, 1, 0), (1, 1, 0), (2, 0, 1)])
        self.assertEqual((result["pairs"], result["seeds"]), (3, 2))
        self.assertAlmostEqual(result["delta"], 1 / 3, places=5)
        self.assertEqual(result["ci95"], [-1, 1])
        self.assertIsNone(_paired_metric([(1, 1, 0), (1, 1, 0)])["ci95"])


@unittest.skipUnless(os.environ.get("RIFTNET_GAME_DIR"), "requires the installed engine")
class ExamEngineTests(unittest.TestCase):
    def setUp(self):
        self.env = RiftEnv(until_realm=None, pin_unit_hashes=True, max_steps=12)
        self.addCleanup(self.env.close)
        self.env.reset(seed=16)
        self.session = self.env.session
        self.game = self.session.game
        self.items = {item.id: item for item in catalog(self.game)}

    def deploy(self):
        with self.session.scope():
            from LevelGen import LevelGenerator

            self.game.level_num = 2
            self.game.next_level = LevelGenerator(3, game=self.game, seed=15).make_level()
            self.game.deploying = True
        self.env._update_mask()
        slot = next(int(index) for index in np.flatnonzero(self.env.action_masks())
                    if DEPLOY_OFFSET <= index < ABORT_DEPLOY)
        obs, _, _, _, info = self.env.step(slot)
        return obs, info

    def test_bank_disk_round_trip_and_paired_determinism(self):
        obs, info = self.deploy()
        with self.session.scope():
            payload = snapshot_entry(self.env)
        state = {"id": "r3-s16", "realm": 3, "seed": 16, "file": "r3-s16.dill"}
        with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temp:
            directory = Path(temp)
            (directory / state["file"]).write_bytes(payload)
            installation = discover()
            write_json(directory / "manifest.json", {"version": BANK_VERSION, "states": [state],
                       "engine": {"fingerprint": installation.fingerprint}})
            loaded, = load_manifest(directory, installation)["states"]
            payload = (directory / loaded["file"]).read_bytes()

        restore_entry(self.env, payload)
        actual = self.env._observation()
        for key in obs:
            np.testing.assert_array_equal(actual[key], obs[key])
        np.testing.assert_array_equal(self.env.action_masks(), info["action_mask"])
        self.assertIsNot(self.session.game, self.game)
        self.assertIs(self.session.game.p1, self.session.game.cur_level.player_unit)
        self.assertIsNotNone(self.session.game.p1._riftnet_unit_hash)

        with patch.object(baseline, "_ppo_slot", return_value=PASS_SLOT):
            before = random.getstate()
            left = play_arm(self.env, payload, state, 0, 5, 1, {"Wolf"}, set())
            self.assertEqual(random.getstate(), before)
            play_arm(self.env, payload, state, 17, 10, 1, {"Wolf"}, set(), item=self.items["spell:Wolf"])
            right = play_arm(self.env, payload, state, 0, 5, 1, {"Wolf"}, set())
        self.assertEqual(left, right)

    def test_engine_gates_for_spells_upgrades_equipment_and_slots(self):
        with self.session.scope():
            player = self.game.p1
            xp, components = player.xp, list(player.components)
            wolf = self.items["spell:Wolf"]
            self.assertTrue(matches(wolf, ("name:wol", "tag:Nature", "cost:1")))
            self.assertIsNone(add_item(self.game, wolf))
            self.assertEqual(add_item(self.game, wolf), "already_owned")
            upgrades = [item for item in self.items.values() if item.spell == "Wolf"]
            self.assertIsNone(add_item(self.game, upgrades[0]))
            self.assertEqual(add_item(self.game, upgrades[0]), "already_owned")
            self.assertIsNone(add_item(self.game, upgrades[1]))
            self.assertEqual(add_item(self.game, upgrades[2]), "upgrade_limit")
            shield = self.items["equipment:Arcane Shield"]
            self.assertIsNone(add_item(self.game, shield))
            self.assertIn(player.equipment[-1], player.buffs)
            self.assertEqual(add_item(self.game, shield), "already_owned")
            for item in self.items.values():
                if item.kind == "spell" and len(player.spells) < self.game.max_spells:
                    add_item(self.game, item)
            self.assertEqual(len(player.spells), 10)
            owned = {spell.name for spell in player.spells}
            unowned = next(item for item in self.items.values() if item.kind == "spell" and item.name not in owned)
            self.assertEqual(add_item(self.game, unowned), "spell_limit")
            self.assertEqual(add_item(self.game, self.items["equipment:Book of Ice"]), "spell_limit")
            self.assertEqual((player.xp, player.components), (xp, components))

    def test_engine_damage_and_death_from_a_summon_credit_its_spell_and_cast(self):
        with self.session.scope():
            game, Level = self.game, self.session.engine.Level
            self.assertIsNone(add_item(game, self.items["spell:Wolf"]))
            spell = game.p1.spells[-1]
            level = game.cur_level
            events = ExamEvents(self.env, {"Wolf"}, set())
            events.listen(level)
            self.addCleanup(events.stop)
            target = next(tile for tile in level.iter_tiles()
                          if tile.can_walk and tile.unit is None and spell.can_cast(tile.x, tile.y))
            action = Action("cast", target.x, target.y, len(game.p1.spells) - 1)
            events.mark_decision(action, [action.spell])
            self.session._step(action)
            wolf = next(unit for unit in level.units if unit.source is spell)
            enemy = next(unit for unit in level.units if Level.are_hostile(game.p1, unit))
            enemy.cur_hp, enemy.shields = 1, 0
            enemy.resists[Level.Tags.Physical] = 0
            wolf_spell = wolf.spells[0]
            level.deal_damage(enemy.x, enemy.y, 1, Level.Tags.Physical, wolf_spell)
            metrics = events.metrics["spell", "Wolf"]
            self.assertEqual([metrics[key] for key in ("opportunities", "casts", "hits", "damage", "kills")],
                             [1, 1, 1, 1, 1])

    def test_equipment_records_a_real_trigger_and_excludes_the_equip_flash(self):
        with self.session.scope():
            game, Level = self.game, self.session.engine.Level
            events = ExamEvents(self.env, set(), {"Arcane Shield"})
            events.listen(game.cur_level)
            self.addCleanup(events.stop)
            self.assertIsNone(add_item(game, self.items["equipment:Arcane Shield"], events))
            self.assertFalse(events.effects["Arcane Shield"])
            spell = game.p1.spells[0]
            self.assertIn(Level.Tags.Arcane, spell.tags)
            tile = next(tile for tile in game.cur_level.iter_tiles() if spell.can_cast(tile.x, tile.y))
            self.session._step(Action("cast", tile.x, tile.y, 0))
            self.assertGreater(events.effects["Arcane Shield"]["state_change"], 0)


if __name__ == "__main__":
    unittest.main()
