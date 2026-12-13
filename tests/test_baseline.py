import os
import unittest

from riftnet import baseline
from riftnet.install import discover


class BaselineStatisticsTests(unittest.TestCase):
    def test_wilson_interval_bounds(self):
        self.assertEqual(baseline.wilson(0, 0), [0.0, 0.0])
        low, high = baseline.wilson(0, 500)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.0076, places=4)
        low, high = baseline.wilson(50, 100)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)
        self.assertAlmostEqual(0.5 - low, high - 0.5, places=4)

    def test_paired_counts_and_exact_mcnemar(self):
        rows = []
        for seed, (first, second) in enumerate([(True, True), (False, True), (False, True), (False, True),
                                                (False, True), (False, True), (True, False), (False, False)]):
            rows += [{"seed": seed, "policy": "a", "realm": 2 if first else 1},
                     {"seed": seed, "policy": "b", "realm": 2 if second else 1}]
        paired = baseline._paired(rows, "a", "b")
        self.assertEqual((paired["both"], paired["only_a"], paired["only_b"], paired["neither"]), (1, 1, 5, 1))
        # Two-sided exact binomial test with 1 of 6 discordant pairs: 2 * 7 / 64.
        self.assertAlmostEqual(paired["mcnemar_p"], 14 / 64, places=6)

    def test_shop_summary_uses_paid_cost_and_counts_choices_when_4_sp_is_affordable(self):
        offer = {"name": "Fire Drake", "cost": 4}
        rows = [{"sp_held_sum": 7, "sp_held_samples": 2, "realms": [], "shop_moments": [
            {"source": "policy", "most_expensive_spell": offer, "sp_spent": 1,
             "chosen": {"kind": "buy_spell", "name": "Wolf", "cost": 1}},
            {"source": "policy", "most_expensive_spell": offer, "sp_spent": 0,
             "chosen": {"kind": "done", "name": None, "cost": 0}},
            {"source": "bonus", "most_expensive_spell": None, "sp_spent": 0,
             "chosen": {"kind": "buy_spell", "name": "Fire Drake", "cost": 4}},
        ]}]
        summary = baseline._shop_summary(rows)
        self.assertEqual(summary["sp_spent_by_cost"], {1: 1})
        self.assertEqual(summary["mean_sp_held"], 3.5)
        self.assertEqual(summary["spell_cost_4_plus_affordable"]["rate"], 1)
        self.assertEqual([choice["kind"] for choice in summary["choices_when_spell_cost_4_plus_affordable"]],
                         ["buy_spell", "done"])


@unittest.skipUnless(os.environ.get("RIFTNET_GAME_DIR"), "set RIFTNET_GAME_DIR for engine integration tests")
class BaselineIntegrationTests(unittest.TestCase):
    def test_results_do_not_depend_on_worker_count(self):
        installation = discover()
        single = baseline.evaluate(installation, ("random", "heuristic"), 100000, 3, 120, 1)
        parallel = baseline.evaluate(installation, ("random", "heuristic"), 100000, 3, 120, 2)
        self.assertEqual(single["episodes"], parallel["episodes"])
        self.assertEqual(single["policies"]["heuristic"]["episodes"], 3)
        for row in single["episodes"]:
            self.assertIn(row["outcome"], baseline.OUTCOMES)
            self.assertLessEqual(row["steps"], 120)
            if row["outcome"] == "clear":
                self.assertIsNotNone(row["floor_clear_step"])
                self.assertLess(row["floor_clear_step"], row["steps"])

    def test_shop_and_orb_fields_cover_terminal_realm_and_free_practice(self):
        installation = discover()
        report = baseline.evaluate(installation, ("heuristic",), 100001, 1, 5, 1,
                                   shop_anytime=True, bonus_practice=1)
        row, = report["episodes"]
        self.assertEqual(row["steps"], row["sp_held_samples"])
        moment = next(moment for moment in row["shop_moments"] if moment["source"] == "bonus")
        self.assertEqual(moment["sp_available"], moment["sp_left"])
        self.assertEqual(moment["sp_spent"], 0)
        realm, = row["realms"]
        self.assertEqual(realm["sp_exit"], row["sp_unspent"])
        self.assertEqual(realm["memory_orbs_present"], realm["memory_orbs_collected"] + realm["memory_orbs_left"])
        self.assertEqual(realm["steps_remaining_at_exit"], 0)
        self.assertTrue(realm["enemies_alive_at_exit"])


@unittest.skipUnless(os.environ.get("RIFTNET_GAME_DIR"), "set RIFTNET_GAME_DIR for engine integration tests")
class FullRunIntegrationTests(unittest.TestCase):
    def test_full_run_continues_past_realm_two_and_spends_sp(self):
        import random

        import numpy as np

        from riftnet.env import RiftEnv
        from riftnet.policies import explorer

        env = RiftEnv(until_realm=None, auto_spend=True)
        try:
            env.reset(seed=100001)
            rng = random.Random(0)
            rewards = []
            while True:
                slots = tuple(map(int, np.flatnonzero(env.action_masks())))
                _, _, terminated, truncated, info = env.step(explorer(env.session, slots, rng))
                rewards.append(info["base_reward"])
                if terminated or truncated:
                    break
            self.assertGreaterEqual(info["realm"], 2)
            self.assertEqual(rewards.count(1.0), info["realm"] - 1)
            self.assertIn(info["outcome"], ("death", "step_limit", "victory"))
            from riftnet.adapter import FIXED_BUILD

            spells = [spell.name for spell in env.session.game.p1.spells]
            self.assertEqual(spells[0], "Magic Missile")
            self.assertGreaterEqual(len(spells), 3)
            self.assertEqual(spells[1:], list(FIXED_BUILD[:len(spells) - 1]))
        finally:
            env.close()


@unittest.skipUnless(os.environ.get("RIFTNET_GAME_DIR"), "set RIFTNET_GAME_DIR for engine integration tests")
class LegalMaskIntegrationTests(unittest.TestCase):
    def test_range_box_scan_matches_full_scan(self):
        import random

        import numpy as np

        from riftnet.adapter import CAST_OFFSET, LEVEL_SIZE, MAX_SPELLS, TILES, legal_actions
        from riftnet.env import RiftEnv
        from riftnet.policies import explorer

        def full_scan(game):
            level = game.cur_level
            return {CAST_OFFSET + index * TILES + y * LEVEL_SIZE + x
                    for index, spell in enumerate(game.p1.spells[:MAX_SPELLS]) if spell.can_pay_costs()
                    for y in range(level.height) for x in range(level.width) if spell.can_cast(x, y)}

        env = RiftEnv(until_realm=None, auto_spend=True, max_steps=200)
        checked = 0
        try:
            for seed in (100002, 100011):
                env.reset(seed=seed)
                rng = random.Random(seed)
                while True:
                    session = env.session
                    with session.scope():
                        if not session.game.deploying:
                            boxed = {slot for slot in legal_actions(session.game, session.engine) if slot >= CAST_OFFSET}
                            self.assertEqual(boxed, full_scan(session.game))
                            checked += 1
                    slots = tuple(map(int, np.flatnonzero(env.action_masks())))
                    _, _, terminated, truncated, _ = env.step(explorer(session, slots, rng))
                    if terminated or truncated:
                        break
        finally:
            env.close()
        self.assertGreater(checked, 100)


if __name__ == "__main__":
    unittest.main()
