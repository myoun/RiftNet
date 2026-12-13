"""Step 14: curriculum, spell bans, exam practice, pickup reward, pinned evaluation hashes."""

import json
import math
import os
from collections import Counter
from importlib import import_module
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from riftnet import baseline
from riftnet.adapter import (ABORT_DEPLOY, DEPLOY_OFFSET, MOVES, PASS_SLOT, SHOP_OFFSET, Action, action_slot,
                             indexed_catalog)
from riftnet.curriculum import (CurriculumPractice, CurriculumStats, LAST_REALM, MAX_PRACTICE, clamp_probability)
from riftnet.env import RiftEnv
from riftnet.exam_practice import ExamPractice, select_items
from riftnet.install import discover
from riftnet.ppo import Config, _Tally, train
from riftnet.spell_bans import BanController, draw_bans, purchase_diversity

ENGINE = os.environ.get("RIFTNET_GAME_DIR")


def spells(count=60):
    return [f"Spell {i}" for i in range(count)]


class BanControllerTests(unittest.TestCase):
    def feed(self, controller, episodes, **kwargs):
        for episode in episodes:
            controller.observe(episode, **kwargs)

    def test_probability_grows_with_popularity_and_is_capped(self):
        controller = BanController(spells(), k=0.5, pmax=0.9, ema=0.05, update_every=10**9)
        # Spell 0 is bought every episode, spell 1 every other, spell 2 every tenth.
        self.feed(controller, [["Spell 0"] + (["Spell 1"] if i % 2 else []) + (["Spell 2"] if i % 10 == 9 else [])
                               for i in range(400)])
        p = controller.probabilities()
        self.assertEqual(p[0], 0.5)  # the favourite gets k
        self.assertTrue(p[0] > p[1] > p[2] > 0)
        self.assertEqual(p[5], 0)  # never bought, never banned
        controller.k = 4.0
        self.assertEqual(controller.probabilities()[0], 0.9)  # capped at pmax
        self.assertLess(controller.probabilities()[2], 0.9)

    def test_nothing_is_banned_before_any_purchase(self):
        self.assertFalse(BanController(spells()).probabilities().any())

    def test_banned_episodes_do_not_make_a_spell_look_unpopular(self):
        controller = BanController(spells(), ema=0.5, update_every=10**9)
        self.feed(controller, [["Spell 0"]] * 10)
        before = controller.rate[0]
        self.feed(controller, [["Spell 3"]] * 10, banned=["Spell 0"])  # Spell 0 could not be bought
        self.assertEqual(controller.rate[0], before)
        self.feed(controller, [["Spell 3"]] * 10)  # purchasable and not bought: now it decays
        self.assertLess(controller.rate[0], before)

    def test_favourites_shift_when_the_agent_switches(self):
        controller = BanController(spells(), ema=0.2, update_every=10**9)
        self.feed(controller, [["Spell 0"]] * 30)
        self.assertEqual(int(controller.probabilities().argmax()), 0)
        self.feed(controller, [["Spell 7"]] * 60)
        self.assertEqual(int(controller.probabilities().argmax()), 7)

    def test_intensity_follows_the_diversity_target(self):
        concentrated = BanController(spells(), target_top10=0.6, k=0.5, update_every=10, window=50)
        self.feed(concentrated, [[f"Spell {i % 5}"] for i in range(100)])  # top-10 share is 1.0
        self.assertGreater(concentrated.k, 0.5)
        diverse = BanController(spells(), target_top10=0.6, k=0.5, update_every=10, window=50)
        self.feed(diverse, [[f"Spell {i % 50}"] for i in range(200)])  # top-10 share is 0.2
        self.assertLess(diverse.k, 0.5)
        runaway = BanController(spells(), k=0.5, update_every=1, window=10, k_max=4.0)
        self.feed(runaway, [["Spell 0"]] * 400)
        self.assertEqual(runaway.k, 4.0)
        tiny = BanController(spells(), k=0.5, update_every=1, window=100, k_min=0.02)
        self.feed(tiny, [[f"Spell {i % 55}"] for i in range(1000)])
        self.assertEqual(tiny.k, 0.02)

    def test_no_adaptation_until_the_window_has_data(self):
        controller = BanController(spells(), k=0.5, update_every=5, window=100)
        self.feed(controller, [["Spell 0"]] * 5)
        self.assertEqual(controller.k, 0.5)

    def test_diversity_metrics(self):
        self.assertEqual(purchase_diversity(Counter()), {"distinct": 0, "top10_share": None, "entropy": None})
        counts = Counter({f"s{i}": 1 for i in range(20)})
        metrics = purchase_diversity(counts)
        self.assertEqual((metrics["distinct"], metrics["top10_share"]), (20, 0.5))
        self.assertAlmostEqual(metrics["entropy"], math.log(20))
        self.assertEqual(purchase_diversity(Counter(a=7))["entropy"], 0.0)

    def test_draws_match_probabilities_and_are_reproducible(self):
        probabilities = np.array([0.0, 1.0, 0.5, 0.9])
        rng = np.random.default_rng(3)
        draws = np.stack([np.isin(range(4), draw_bans(rng, probabilities)) for _ in range(4000)])
        self.assertEqual(draws[:, 0].sum(), 0)
        self.assertEqual(draws[:, 1].sum(), 4000)
        self.assertAlmostEqual(draws[:, 2].mean(), 0.5, delta=0.05)
        self.assertAlmostEqual(draws[:, 3].mean(), 0.9, delta=0.03)
        np.testing.assert_array_equal(draw_bans(np.random.default_rng(9), probabilities),
                                      draw_bans(np.random.default_rng(9), probabilities))

    def test_invalid_settings(self):
        for kwargs in ({"target_top10": 0}, {"pmax": 0}, {"ema": 2}, {"k": 100}):
            with self.assertRaises(ValueError):
                BanController(spells(), **kwargs)


class CurriculumStatsTests(unittest.TestCase):
    def make(self, **kwargs):
        stats = CurriculumStats(**kwargs)
        for realm in range(2, 8):
            stats.capture(realm, 1000, 0.1)
        return stats

    def visits(self, stats, realm, cleared, times):
        for _ in range(times):
            stats.episode({"curriculum_visits": {realm: cleared}, "done": True})

    def test_hard_realms_get_the_largest_weight_and_ineligible_realms_none(self):
        stats = self.make()
        for realm in range(2, 8):
            self.visits(stats, realm, False, 10 if realm == 5 else 0)
            self.visits(stats, realm, True, 10 if realm != 5 else 0)
        weights = stats.weights()
        self.assertEqual(len(weights), LAST_REALM + 1)
        self.assertAlmostEqual(weights.sum(), 1.0)
        self.assertEqual(int(weights.argmax()), 5)
        self.assertEqual(weights[[0, 1, 8, 20]].tolist(), [0, 0, 0, 0])
        self.assertTrue((weights[2:8] > 0).all())

    def test_value_error_breaks_ties_between_equal_failure_rates(self):
        stats = self.make(staleness=0.0)
        stats.add_errors({4: (30.0, 10), 6: (5.0, 10)})
        weights = stats.weights()
        self.assertGreater(weights[4], weights[6])

    def test_staleness_pulls_in_realms_not_practiced_for_a_long_time(self):
        for staleness, expect_raise in ((0.0, False), (1.0, True)):
            stats = self.make(staleness=staleness)
            self.visits(stats, 3, False, 20)  # realm 3 is the hardest
            for _ in range(30):
                stats.episode({"curriculum_practice": True, "curriculum_realm": 3, "realm": 3, "done": True})
            weights = stats.weights()
            if expect_raise:
                self.assertEqual(weights[3], 0)  # just practiced; every other realm never was
                self.assertGreater(weights[2], 0)
            else:
                self.assertEqual(int(weights.argmax()), 3)

    def test_temperature_controls_concentration(self):
        sharp, flat = self.make(temperature=0.2, staleness=0), self.make(temperature=5.0, staleness=0)
        for stats in (sharp, flat):
            for realm, fails in zip(range(2, 8), (0, 2, 4, 6, 8, 10)):
                self.visits(stats, realm, False, fails)
                self.visits(stats, realm, True, 10 - fails)
        self.assertGreater(sharp.weights().max(), 0.9)
        self.assertLess(flat.weights().max(), 0.3)

    def test_stats_reports_per_realm_rates(self):
        stats = self.make()
        self.visits(stats, 4, True, 3)
        self.visits(stats, 4, False, 1)
        stats.episode({"curriculum_practice": True, "curriculum_realm": 4, "realm": 5, "done": True,
                       "curriculum_visits": {4: True}, "curriculum_restore_seconds": 0.1})
        summary = stats.summary()
        row = summary["curriculum_by_realm"]["4"]
        self.assertEqual((row["attempts"], row["practice_episodes"]), (5, 1))
        self.assertAlmostEqual(row["pass_rate"], 0.8)
        self.assertGreater(row["priority"], 0)
        self.assertEqual(summary["curriculum_practice_episodes"], 1)
        self.assertEqual(summary["curriculum_snapshot_mean_restore_ms"], 100.0)
        stats.reset_window()
        self.assertEqual(stats.summary()["curriculum_practice_episodes"], 0)

    def test_invalid_settings(self):
        with self.assertRaises(ValueError):
            CurriculumStats(temperature=0)
        with self.assertRaises(ValueError):
            CurriculumStats(staleness=1.5)
        with self.assertRaises(ValueError):
            CurriculumPractice(0.5, span=0)

    def test_probability_is_clamped_to_keep_full_games(self):
        self.assertEqual(clamp_probability(0.5), 0.5)
        self.assertEqual(clamp_probability(1.0), MAX_PRACTICE)
        self.assertLessEqual(MAX_PRACTICE, 0.6)


class CurriculumVisitTests(unittest.TestCase):
    def game(self, level_num, *, cleared=False, gameover=False, victory=False):
        from types import SimpleNamespace

        return SimpleNamespace(level_num=level_num, level_cleared=cleared, gameover=gameover, victory=victory)

    def test_clear_death_and_span_end_are_recorded(self):
        practice = CurriculumPractice(1.0, span=2)
        practice.begin(5)
        practice.visits[5] = False
        self.assertFalse(practice.on_step(self.game(5), False))
        practice.on_step(self.game(5, cleared=True), False)
        self.assertTrue(practice.on_step(self.game(6), True))  # a new realm entry may be captured
        self.assertEqual(practice.visits, {5: True, 6: False})
        self.assertFalse(practice.reaches_span(self.game(6)))
        practice.on_step(self.game(6, cleared=True), False)
        self.assertTrue(practice.on_step(self.game(7), True))
        self.assertTrue(practice.reaches_span(self.game(7)))
        practice.finish(self.game(7))
        self.assertEqual((practice.visits, practice.ended), ({5: True, 6: True}, True))
        # Dying leaves the realm recorded as not cleared, and is not a span end.
        practice.begin(5)
        practice.visits[5] = False
        practice.on_step(self.game(5, gameover=True), False)
        practice.finish(self.game(5, gameover=True))
        self.assertEqual((practice.visits, practice.ended), ({5: False}, False))

    def test_full_games_are_never_truncated_by_the_span(self):
        practice = CurriculumPractice(1.0)
        practice.begin()
        self.assertFalse(practice.reaches_span(self.game(15)))
        self.assertIsNone(practice.end_realm)
        self.assertFalse(practice.on_step(self.game(1), True))  # realm 1 is never a snapshot


class CurriculumChoiceTests(unittest.TestCase):
    def test_choice_follows_weights_among_realms_held_here(self):
        practice = CurriculumPractice(1.0)
        practice.snapshots = {3: [b"three"], 5: [b"five-a", b"five-b"], 9: []}
        practice.weights = np.zeros(LAST_REALM + 1)
        practice.weights[[3, 5, 9, 12]] = 1, 3, 100, 100  # realm 9 is empty and 12 absent: never chosen
        rng = np.random.default_rng(0)
        realms = Counter(practice.choose(rng)[0] for _ in range(2000))
        self.assertEqual(set(realms), {3, 5})
        self.assertAlmostEqual(realms[5] / 2000, 0.75, delta=0.04)
        self.assertIn(practice.choose(rng)[1], (b"three", b"five-a", b"five-b"))

    def test_falls_back_to_uniform_without_weights(self):
        practice = CurriculumPractice(1.0)
        practice.snapshots = {2: [b"a"], 4: [b"b"]}
        rng = np.random.default_rng(1)
        self.assertEqual(set(practice.choose(rng)[0] for _ in range(100)), {2, 4})
        practice.weights = np.zeros(LAST_REALM + 1)
        self.assertEqual(set(practice.choose(rng)[0] for _ in range(100)), {2, 4})

    def test_buffer_capacity_and_refresh(self):
        practice = CurriculumPractice(1.0, capacity=2, refresh=0.0)
        rng = np.random.default_rng(0)
        self.assertTrue(practice.wants_capture(5, rng))
        practice.snapshots[5] = [b"x", b"y"]
        self.assertFalse(practice.wants_capture(5, rng))
        self.assertTrue(practice.wants_capture(6, rng))


class TallyTests(unittest.TestCase):
    def episode(self, **overrides):
        base = dict(done=True, outcome="death", realm=5, level_cleared=False, length=100, start_spell="Wolf",
                    had_forced_buys=False, cast=False, cast_on_enemy=False)
        return {**base, **overrides}

    def test_curriculum_practice_is_excluded_from_normal_metrics(self):
        tally = _Tally(curriculum=True)
        control = _Tally()
        normal = self.episode()
        tally.add(normal)
        control.add(normal)
        for step in (dict(done=False), dict()):
            tally.add(self.episode(curriculum_practice=True, curriculum_realm=4, realm=6, **step))
        self.assertEqual(tally.summary(), control.summary())

    def test_ban_diversity_and_pickup_metrics(self):
        tally = _Tally()
        tally.add(self.episode(realm=4, bought_spells=["A", "B"], banned_spells=["C"], ban_active=True,
                               pickups={"memory_orb": 2}))
        tally.add(self.episode(realm=8, bought_spells=["A", "C"], banned_spells=[], ban_active=False,
                               pickups={"memory_orb": 1, "component": 1}))
        summary = tally.summary()
        self.assertEqual(summary["distinct_spells_bought"], 3)
        self.assertEqual((summary["mean_realm_banned_episodes"], summary["mean_realm_unbanned_episodes"]), (4, 8))
        self.assertEqual((summary["episodes_banned"], summary["episodes_unbanned"]), (1, 1))
        self.assertEqual(summary["top10_purchase_share"], 1.0)
        self.assertEqual(summary["mean_bans_per_banned_episode"], 1.0)
        self.assertEqual(summary["pickups_per_episode"], {"component": 0.5, "memory_orb": 1.5})

    def test_exam_practice_use_is_counted_per_item(self):
        tally = _Tally(curriculum=True)
        for used in (True, False, True):
            tally.add(self.episode(curriculum_practice=True, curriculum_realm=3, exam_item={"id": "spell:Fireball", "used": used}))
        summary = tally.summary()
        self.assertEqual(summary["exam_practice_by_item"], {"spell:Fireball": {"grants": 3, "used": 2}})
        self.assertAlmostEqual(summary["exam_practice_use_rate"], 0.6667, places=4)

    def test_flags_off_summary_has_no_new_keys(self):
        tally = _Tally()
        tally.add(self.episode())
        self.assertFalse({"distinct_spells_bought", "pickups_per_episode", "exam_practice_grants"} & set(tally.summary()))


def exam_report(*rows):
    items = []
    for kind, name, status, usage, delta, spell, extra in rows:
        items.append({"id": f"{kind}:{name}", "kind": kind, "name": name, "tags": ["Fire"], "cost": 2, "spell": spell,
                      "slot": "weapon" if kind == "equipment" else None, "tier": 4 if kind == "equipment" else None,
                      "paired_runs": extra.get("paired_runs", 4), "status": status, "usage_rate": usage,
                      "metrics": {"clear_rate": {"delta": delta}}})
    return {"items": items}


class ExamPracticeSelectionTests(unittest.TestCase):
    def test_unused_hurting_barely_used_and_no_benefit_items_are_selected(self):
        report = exam_report(("spell", "Never Cast", "unused", 0.0, 0.0, None, {}),
                             ("spell", "Harmful", "hurts", 0.3, -0.2, None, {}),
                             ("spell", "Rare", "used", 0.01, 0.1, None, {}),
                             ("spell", "Useless", "used", 0.4, -0.05, None, {}),
                             ("spell", "Good", "helps", 0.5, 0.3, None, {}),
                             ("spell", "Fine", "used", 0.5, 0.0, None, {}) ,
                             ("spell", "Untested", "unused", 0.0, None, None, {"paired_runs": 0}),
                             ("equipment", "Idle Hat", "unused", 0.0, 0.0, None, {}),
                             ("upgrade", "Bigger", "unused", 0.0, 0.0, "Fireball", {}))
        chosen = {item.name: reason for item, reason in select_items(report)}
        self.assertEqual(chosen, {"Never Cast": "unused", "Harmful": "hurts", "Rare": "barely_used",
                                  "Useless": "no_benefit", "Fine": "no_benefit", "Idle Hat": "unused",
                                  "Bigger": "unused"})
        item = next(item for item, _ in select_items(report) if item.name == "Bigger")
        self.assertEqual((item.kind, item.spell, item.id), ("upgrade", "Fireball", "upgrade:Fireball:Bigger"))

    def test_bad_reports_are_rejected(self):
        for report in ({}, {"items": [{"id": "x"}]}, {"items": "no"}):
            with self.assertRaisesRegex(ValueError, "exam report"):
                select_items(report)
        helpful = exam_report(("spell", "Good", "helps", 0.5, 0.3, None, {}))
        with self.assertRaisesRegex(ValueError, "no unused"):
            ExamPractice(select_items(helpful), 0.5)
        with self.assertRaises(ValueError):
            ExamPractice([("x", "y")], 1.5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "bad.json")
            path.write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "valid JSON"):
                ExamPractice.load(path, 0.5)

    def test_real_step13_report_format_loads(self):
        sample = Path(os.environ.get("RIFTNET_EXAM_SAMPLE", r"D:\RiftNet\artifacts\archive\step13-evidence\exam-equipment-fi-s10-sample.json"))
        if not sample.exists():
            self.skipTest("no step 13 exam sample available")
        practice = ExamPractice.load(sample, 0.5)
        self.assertTrue(all(item.kind in ("spell", "upgrade", "equipment") for item, _ in practice.items))


class ConfigValidationTests(unittest.TestCase):
    def test_conflicting_or_invalid_options_are_rejected(self):
        cases = (
            (dict(curriculum=0.5), "full-run"),
            (dict(curriculum=1.5, until_realm=None), "curriculum"),
            (dict(curriculum=0.5, curriculum_span=0, until_realm=None), "curriculum_span"),
            (dict(spell_bans=True), "build_choice"),
            (dict(ban_episode_frac=2.0), "ban_episode_frac"),
            (dict(exam_practice="x.json"), "exam_practice"),
            (dict(pickup_reward=-1.0), "pickup_reward"),
            (dict(pickup_reward=float("inf")), "pickup_reward"),
        )
        for options, message in cases:
            with self.subTest(options=options):
                with self.assertRaisesRegex(ValueError, message):
                    train(None, Config(**options), None)

    def test_defaults_leave_everything_off(self):
        config = Config()
        self.assertEqual((config.curriculum, config.spell_bans, config.exam_practice, config.pickup_reward),
                         (0.0, False, None, 0.0))


class CommandLineTests(unittest.TestCase):
    def parse(self, *argv):
        from riftnet import cli

        seen = []
        with patch.object(cli, "_run", side_effect=lambda args: seen.append(args) or {}):
            cli.main(list(argv))
        return seen[0]

    def resolved(self, *argv):
        from riftnet import cli, settings

        args = self.parse("train", "--out-dir", "x", *argv)
        return settings.resolve_train(cli._cli_settings(args)).config

    def test_train_flags_default_off_and_parse(self):
        config = self.resolved()
        self.assertEqual((config.curriculum, config.spell_bans, config.exam_practice, config.pickup_reward),
                         (0.0, False, None, 0.0))
        self.assertEqual((config.curriculum_span, config.ban_episode_frac, config.ban_target_top10, config.ban_k,
                          config.exam_practice_frac), (2, 0.5, 0.6, 0.5, 0.5))
        config = self.resolved("--full-run", "--curriculum", "0.5", "--spell-bans",
                               "--ban-episode-frac", "0.4", "--exam-practice", "exam.json", "--exam-practice-frac", "0.3",
                               "--pickup-reward", "0.1", "--curriculum-span", "3")
        self.assertEqual((config.curriculum, config.spell_bans, config.ban_episode_frac, config.pickup_reward,
                          config.curriculum_span), (0.5, True, 0.4, 0.1, 3))
        self.assertEqual(config.exam_practice, "exam.json")

    def test_evaluations_pin_by_default_with_an_opt_out(self):
        self.assertFalse(self.parse("baseline").no_pin_hashes)
        self.assertTrue(self.parse("baseline", "--no-pin-hashes").no_pin_hashes)
        self.assertFalse(self.parse("exam", "--checkpoint", "m.pt").no_pin_hashes)
        self.assertTrue(self.parse("exam", "--checkpoint", "m.pt", "--no-pin-hashes").no_pin_hashes)


@unittest.skipUnless(ENGINE, "set RIFTNET_GAME_DIR for engine integration tests")
class EngineTestCase(unittest.TestCase):
    PROFILE = dict(until_realm=None, shaping=True, pin_unit_hashes=True, full_info=True, rift_choice=True,
                   portal_info=True, auto_preview=True, shop_anytime=True, shrines=True, craft_choice=True,
                   start_spell="Wolf")

    def make_env(self, **kwargs):
        env = RiftEnv(**{**self.PROFILE, **kwargs})
        self.addCleanup(env.close)
        return env

    def deploy(self, env, realm, seed=0):
        """Put the player into a freshly generated ``realm`` through a regular deploy action."""
        game = env.session.game
        with env.session.scope():
            level = import_module("LevelGen").LevelGenerator(realm, game=game, seed=seed).make_level()
            game.level_num = realm - 1
            game.next_level, game.deploying = level, True
            env._choosing_rift = False
        env._update_mask()
        start = level.start_pos
        slot = action_slot(Action("deploy", start.x, start.y))
        if not env.action_masks()[slot]:
            slot = next(int(index) for index in np.flatnonzero(env.action_masks()) if DEPLOY_OFFSET <= index < ABORT_DEPLOY)
        return env.step(slot)

    def clear_enemies(self, env):
        with env.session.scope():
            game = env.session.game
            for unit in list(game.cur_level.units):
                if unit.team != game.p1.team:
                    unit.kill(trigger_death_event=False)

    def shop_slot(self, env, name):
        game = env.session.game
        return next(SHOP_OFFSET + index for index, spell in indexed_catalog(game) if spell.name == name)


class SpellBanEngineTests(EngineTestCase):
    def test_banned_spell_is_unavailable_in_mask_and_observation_like_an_unaffordable_one(self):
        plain = self.make_env(build_choice=True)
        banning = self.make_env(build_choice=True, spell_bans=True, ban_episode_frac=1.0)
        plain.reset(seed=4)
        game = plain.session.game
        with plain.session.scope():
            game.p1.xp = 30
        plain._shop_signature = None
        plain._update_mask()
        affordable = [slot for slot in np.flatnonzero(plain.action_masks()) if SHOP_OFFSET <= slot < SHOP_OFFSET + 255]
        self.assertGreater(len(affordable), 3)
        victim = affordable[2]
        probabilities = np.zeros(255)
        probabilities[victim - SHOP_OFFSET] = 1.0
        banning.ban_probs = probabilities
        banning.reset(seed=4)
        with banning.session.scope():
            banning.session.game.p1.xp = 30
        banning._shop_signature = None
        banning._update_mask()
        observation = banning._observation()
        reference = plain._observation()
        self.assertFalse(banning.action_masks()[victim])
        self.assertTrue(plain.action_masks()[victim])
        row = victim - SHOP_OFFSET
        self.assertEqual(observation["shop_items"][row, 1], 0)  # "available"
        self.assertEqual(reference["shop_items"][row, 1], 1)
        # Everything else about the shop looks the same, and no other action changed.
        others = np.ones(len(banning.action_masks()), dtype=bool)
        others[victim] = False
        np.testing.assert_array_equal(banning.action_masks()[others], plain.action_masks()[others])
        keep = np.ones(observation["shop_items"].shape, dtype=bool)
        keep[row, 1] = False
        np.testing.assert_array_equal(observation["shop_items"][keep], reference["shop_items"][keep])
        self.assertEqual(banning._banned_names, (banning.session.game.all_player_spells[row].name,))

    def test_unbanned_episodes_are_untouched(self):
        plain = self.make_env(build_choice=True)
        free = self.make_env(build_choice=True, spell_bans=True, ban_episode_frac=0.0)
        free.ban_probs = np.ones(255)
        a, _ = plain.reset(seed=5)
        b, info = free.reset(seed=5)
        self.assertEqual(free._banned, frozenset())
        for key in a:
            if key != "rift_previews":
                np.testing.assert_array_equal(a[key], b[key])

    def test_fraction_and_requirements(self):
        env = self.make_env(build_choice=True, spell_bans=True, ban_episode_frac=0.5)
        env.ban_probs = np.ones(255)
        flags = []
        for seed in range(40):
            env.reset(seed=seed)
            flags.append(bool(env._banned))
        self.assertTrue(10 <= sum(flags) <= 30)
        with self.assertRaisesRegex(ValueError, "spell_bans require"):
            RiftEnv(spell_bans=True)

    def test_purchases_are_tracked_and_bans_do_not_block_the_starting_spell(self):
        env = self.make_env(build_choice=True, spell_bans=True, ban_episode_frac=1.0)
        probabilities = np.zeros(255)
        env.ban_probs = probabilities
        env.reset(seed=6)
        with env.session.scope():
            env.session.game.p1.xp = 40
        env._shop_signature = None
        env._update_mask()
        slot = next(int(s) for s in np.flatnonzero(env.action_masks()) if SHOP_OFFSET <= s < SHOP_OFFSET + 255)
        name = env.session.game.all_player_spells[slot - SHOP_OFFSET].name
        env.step(slot)
        self.assertEqual(env._spell_purchases, [name])
        env.reset(seed=7)
        self.assertEqual(env._spell_purchases, [])
        self.assertEqual(env.session.starting_spell, "Wolf")


class CurriculumEngineTests(EngineTestCase):
    def test_entries_are_captured_per_realm_and_restored_with_visit_tracking(self):
        env = self.make_env(curriculum=1.0, bonus_practice=1)
        env.reset(seed=16)
        cur = env._curriculum
        self.assertFalse(cur.is_practice)
        _, _, terminated, truncated, info = self.deploy(env, 5)
        self.assertFalse(terminated or truncated)
        self.assertEqual({realm: len(buffer) for realm, buffer in cur.snapshots.items()}, {5: 1})
        self.assertEqual(cur.capture_stats[0], 5)
        self.assertEqual(cur.visits, {1: False, 5: False})
        self.clear_enemies(env)
        env.step(PASS_SLOT)
        self.assertTrue(cur.visits[5])
        # Resume: the realm choice follows the shared weights, the episode starts at the saved entry.
        cur.weights = np.zeros(LAST_REALM + 1)
        cur.weights[5] = 1
        _, restored = env.reset(seed=99)
        self.assertTrue(cur.is_practice)
        self.assertEqual((cur.start_realm, restored["realm"], cur.visits), (5, 5, {5: False}))
        self.assertEqual(cur.end_realm, 7)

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

    def test_fast_snapshot_round_trip_replays_the_same_trajectory(self):
        env = self.make_env(curriculum=1.0, bonus_practice=1, forced_prob=1, forced_max=2)
        env.reset(seed=16)
        observation, _, _, _, info = self.deploy(env, 5)
        game = env.session.game
        snapshot, = env._curriculum.snapshots[5]
        self.assertTrue(type(snapshot).__name__ == "FastSnapshot")
        rng = env.session._rng
        counters = env.session._unit_hash_counter.__reduce__()
        slots, trajectory = [], []
        for _ in range(8):
            choices = np.flatnonzero(env.action_masks()[DEPLOY_OFFSET - 18 * 18 * 10:DEPLOY_OFFSET])
            slot = int(choices[len(choices) // 2]) + DEPLOY_OFFSET - 18 * 18 * 10 if len(choices) else PASS_SLOT
            result = env.step(slot)
            slots.append(slot)
            trajectory.append((result, env.session._rng, game.cur_level.random.getstate()))
            if result[2] or result[3]:
                break
        env.session._rng = rng
        reset_obs, reset_info = env.reset(seed=91)
        self.assertTrue(env._curriculum.is_practice)
        self.assert_state_equal(observation, reset_obs)
        self.assert_state_equal({key: info[key] for key in reset_info}, reset_info)
        self.assertEqual(env.session._unit_hash_counter.__reduce__(), counters)
        game2 = env.session.game
        self.assertIsNot(game, game2)
        self.assertIs(game2.cur_level.random, game2.cur_level.gen_params.random)
        for spell in game2.p1.spells:
            self.assertTrue(any(spell is item for item in game2._riftnet_shop_catalogs[0]))
        for slot, expected in zip(slots, trajectory):
            result = env.step(slot)
            self.assert_state_equal(expected, (result, env.session._rng, game2.cur_level.random.getstate()))

    def test_practice_ends_as_a_truncation_after_the_practiced_realms(self):
        env = self.make_env(curriculum=1.0)
        env.reset(seed=16)
        self.deploy(env, 5)
        env.reset(seed=99)
        cur = env._curriculum
        self.assertTrue(cur.is_practice)
        self.clear_enemies(env)
        env.step(PASS_SLOT)
        _, _, terminated, truncated, _ = self.deploy(env, 6)
        self.assertFalse(terminated or truncated)
        self.clear_enemies(env)
        env.step(PASS_SLOT)
        _, _, terminated, truncated, info = self.deploy(env, 7)
        self.assertEqual((terminated, truncated), (False, True))
        self.assertEqual(info["outcome"], "practice_end")
        # The realm entered at the end was never played, so it is not reported as an attempt.
        self.assertEqual(cur.visits, {5: True, 6: True})

    def test_zero_never_invokes_snapshot_logic_and_options_are_exclusive(self):
        env = self.make_env(curriculum=0)
        with patch.object(CurriculumPractice, "capture", side_effect=AssertionError("flag off")):
            env.reset(seed=16)
            self.deploy(env, 5)
        self.assertIsNone(env._curriculum)
        with self.assertRaisesRegex(ValueError, "full runs"):
            RiftEnv(curriculum=0.5)
        with self.assertRaisesRegex(ValueError, "curriculum"):
            RiftEnv(curriculum=2, until_realm=None)


class ExamPracticeEngineTests(EngineTestCase):
    def report_for(self, env, names):
        rows = [("spell", name, "unused", 0.0, 0.0, None, {}) for name in names]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as stream:
            json.dump(exam_report(*rows), stream)
        self.addCleanup(os.unlink, stream.name)
        return stream.name

    def test_granted_spell_is_added_and_its_use_is_reported(self):
        probe = self.make_env()
        probe.reset(seed=16)
        owned = {spell.name for spell in probe.session.game.p1.spells}
        name = next(spell.name for spell in probe.session.game.all_player_spells if spell.name not in owned)
        env = self.make_env(curriculum=1.0, exam_practice=self.report_for(probe, [name]), exam_practice_frac=1.0)
        env.reset(seed=16)
        self.deploy(env, 5)
        self.assertEqual(len(env._curriculum.snapshots[5]), 1)
        env.reset(seed=99)  # resumes from the snapshot and grants the item
        game = env.session.game
        self.assertIn(name, [spell.name for spell in game.p1.spells])
        self.assertIsNotNone(env._exam_usage)
        self.assertEqual(env.action_masks().shape, (env.action_space.n,))
        summary = env._exam_usage.finish()
        self.assertEqual((summary["id"], summary["kind"]), (f"spell:{name}", "spell"))
        self.assertIn("used", summary)
        env.reset(seed=3)  # the next episode starts clean (another practice episode may grant again)
        self.assertIsNot(env._exam_usage, summary)

    def test_fraction_zero_grants_nothing_and_normal_episodes_never_grant(self):
        probe = self.make_env()
        probe.reset(seed=16)
        name = probe.session.game.all_player_spells[-1].name
        path = self.report_for(probe, [name])
        env = self.make_env(curriculum=1.0, exam_practice=path, exam_practice_frac=0.0)
        env.reset(seed=16)
        self.deploy(env, 5)
        env.reset(seed=99)
        self.assertTrue(env._curriculum.is_practice)
        self.assertIsNone(env._exam_usage)
        full = self.make_env(curriculum=0.0001, exam_practice=path, exam_practice_frac=1.0)
        full.reset(seed=16)
        self.assertIsNone(full._exam_usage)

    def test_requires_practice_episodes(self):
        with self.assertRaisesRegex(ValueError, "exam_practice needs"):
            RiftEnv(exam_practice="x.json")


class PickupRewardEngineTests(EngineTestCase):
    PROFILE = dict(until_realm=None, shaping=False, pin_unit_hashes=True, start_spell="Wolf")

    def place(self, env, kind):
        """Put one pickup on a free floor tile next to the player; return the move slot that steps on it."""
        game = env.session.game
        level, player = game.cur_level, game.p1
        mask = env.action_masks()
        with env.session.scope():
            Level = env.session.engine.Level
            if kind == "memory_orb":
                prop = Level.MemoryOrb()
            elif kind == "ruby_heart":
                prop = Level.HeartDot()
            else:
                prop = Level.ComponentPickup(import_module("Components").BurningEmber())
            for slot, (dx, dy) in enumerate(MOVES):
                x, y = player.x + dx, player.y + dy
                if mask[slot] and level.tiles[x][y].prop is None:
                    level.add_prop(prop, x, y)
                    return slot, prop
        self.fail("no free neighbouring tile")

    def test_each_pickup_kind_pays_once_and_only_when_picked_up(self):
        for kind in ("memory_orb", "ruby_heart", "component"):
            with self.subTest(kind=kind):
                env = self.make_env(pickup_reward=0.25)
                env.reset(seed=11)
                self.assertTrue(env._pickups == Counter())
                game = env.session.game
                self.assertTrue(game.cur_level.has_enemy_units())  # in combat: still paid
                slot, prop = self.place(env, kind)
                before = (game.p1.xp, game.p1.max_hp, len(game.p1.components))
                _, reward, terminated, truncated, info = env.step(slot)
                self.assertFalse(terminated or truncated)
                self.assertEqual(reward, 0.25)
                self.assertEqual(info["base_reward"], 0.0)  # the unshaped reward is untouched
                self.assertEqual(env._pickups, Counter({kind: 1}))
                after = (game.p1.xp, game.p1.max_hp, len(game.p1.components))
                self.assertEqual([a - b for a, b in zip(after, before)],
                                 {"memory_orb": [1, 0, 0], "ruby_heart": [0, 25, 0], "component": [0, 0, 1]}[kind])
                self.assertNotIn(prop, game.cur_level.props)

    def test_creating_or_leaving_items_pays_nothing(self):
        env = self.make_env(pickup_reward=0.25)
        env.reset(seed=11)
        slot, prop = self.place(env, "memory_orb")
        # Step away from the orb: it is still on the floor, nothing is paid.
        game = env.session.game
        away = next(s for s in np.flatnonzero(env.action_masks()[:len(MOVES)]) if s != slot)
        _, reward, *_ = env.step(int(away))
        self.assertEqual(reward, 0.0)
        _, reward, *_ = env.step(PASS_SLOT)
        self.assertEqual(reward, 0.0)
        self.assertEqual(env._pickups, Counter())
        self.assertIn(prop, game.cur_level.props)

    def test_items_that_vanish_without_an_effect_on_the_player_are_not_paid(self):
        env = self.make_env(pickup_reward=0.25)
        env.reset(seed=11)
        game = env.session.game
        slot, prop = self.place(env, "memory_orb")
        level = game.cur_level
        held = (game.p1.xp, game.p1.max_hp, len(game.p1.components))
        with env.session.scope():
            level.remove_prop(prop)  # terrain rewrite, say: gone, but the player gained nothing
        self.assertEqual(env._collected([prop], level, held), 0)
        game.p1.xp += 1  # an actual gain
        self.assertEqual(env._collected([prop], level, held), 1)

    def test_flag_off_pays_nothing_and_tracks_nothing(self):
        env = self.make_env()
        env.reset(seed=11)
        slot, _ = self.place(env, "memory_orb")
        _, reward, *_ = env.step(slot)
        self.assertEqual(reward, 0.0)
        self.assertIsNone(env._pickups)
        with self.assertRaisesRegex(ValueError, "pickup_reward"):
            RiftEnv(pickup_reward=-0.1)


class PinnedEvaluationTests(unittest.TestCase):
    @unittest.skipUnless(ENGINE, "set RIFTNET_GAME_DIR for engine integration tests")
    def test_repeated_evaluations_with_pinned_hashes_are_identical(self):
        installation = discover()
        runs = [baseline.evaluate(installation, ("random", "heuristic"), 100000, 6, 120, jobs) for jobs in (1, 2)]
        self.assertTrue(all(run["pin_unit_hashes"] for run in runs))
        self.assertEqual(runs[0]["episodes"], runs[1]["episodes"])  # every per-episode record, both policies
        for key in ("realm_reached", "final_realms", "outcomes", "mean_return", "outcome_by_final_realm"):
            self.assertEqual(runs[0]["policies"]["heuristic"][key], runs[1]["policies"]["heuristic"][key])

    @unittest.skipUnless(ENGINE, "set RIFTNET_GAME_DIR for engine integration tests")
    def test_opt_out_is_reported(self):
        report = baseline.evaluate(discover(), ("heuristic",), 100000, 1, 5, 1, pin_unit_hashes=False)
        self.assertFalse(report["pin_unit_hashes"])


class ItemsLeftTests(unittest.TestCase):
    def test_summary_splits_left_items_by_kind_and_whether_enemies_were_alive(self):
        rows = [{"realms": [
            {"items_present": {"memory_orb": 3, "component": 1}, "items_left": {"memory_orb": 2, "component": 1},
             "enemies_alive_at_exit": True},
            {"items_present": {"memory_orb": 2, "ruby_heart": 1}, "items_left": {"memory_orb": 1},
             "enemies_alive_at_exit": False},
            {"memory_orbs_present": 0}]}]  # old-format realm record
        table = baseline._items_left_summary(rows)
        self.assertEqual(table["memory_orb"], {"present": 5, "left": 3, "left_enemies_alive": 2, "left_after_clear": 1})
        self.assertEqual(table["component"], {"present": 1, "left": 1, "left_enemies_alive": 1, "left_after_clear": 0})
        self.assertEqual(table["ruby_heart"], {"present": 1, "left": 0, "left_enemies_alive": 0, "left_after_clear": 0})

    @unittest.skipUnless(ENGINE, "set RIFTNET_GAME_DIR for engine integration tests")
    def test_evaluation_rows_carry_item_counts(self):
        report = baseline.evaluate(discover(), ("heuristic",), 100001, 2, 40, 1, shop_anytime=True)
        for row in report["episodes"]:
            for realm in row["realms"]:
                for kind, left in realm["items_left"].items():
                    self.assertLessEqual(left, realm["items_present"][kind])
                self.assertTrue(set(realm["items_present"]) <= set(baseline.ITEM_KINDS))
        table = report["policies"]["heuristic"]["items_left_at_exit"]
        self.assertEqual(set(table), set(baseline.ITEM_KINDS))


if __name__ == "__main__":
    unittest.main()
