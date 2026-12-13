import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from riftnet.adapter import (ABORT_DEPLOY, PASS_SLOT, Action, HeadlessSession, buy_starting_spell,
                            decode, legal_actions, starting_spell_pool)
from riftnet.advisor import AdvisorPolicy, LiveAdvisorState, action_label
from riftnet.advisor_start import load_start_stats, rank_starting_spells
from riftnet.env import RiftEnv
from riftnet.install import discover
from riftnet.policies import explorer
from riftnet.ppo import PRIOR_BUILDS, build
from riftnet.replay import fixed_frame_deadline, snapshot
from tests.advisor_gui_scenario import (ANYTIME_CONFIG, ANYTIME_FLAGS, ANYTIME_STEPS, anytime_decision,
                                        assert_observation_equal, fund_anytime_game)


class PolicyTests(unittest.TestCase):
    def test_optional_start_stats(self):
        assert load_start_stats(None) is None
        with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            report = Path(directory) / "eval.json"
            report.write_text('{"policies":{"ppo":{"by_start_spell":{"Wolf":{"mean_realm":4.97}}}}}',
                              encoding="utf-8")
            assert load_start_stats(report) == {"Wolf": 4.97}
            report.write_text('{"policies":{"ppo":{"by_start_spell":{"Wolf":{"mean_realm":null}}}}}',
                              encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "mean_realm"):
                load_start_stats(report)

    def test_ranked_advice_uses_all_legal_slots_and_preview_scores(self):
        class Model:
            obs_keys = ("test",)
            long_value = True
            shop_anytime = True
            shrines = True
            calls = 0

            def preview_scores(self, inputs, previews):
                assert inputs["test"].shape == (1, 1)
                assert previews == [(0, {"tile": 15})]
                return 3

            def __call__(self, inputs, *, include_long, preview_delta, mask):
                assert include_long and preview_delta == 3
                assert mask.tolist() == [[True, True, False, True, True]]
                self.calls += 1
                return torch.tensor([[1.0, 1.0, 99.0, 0.0, 3.0]]), torch.tensor([0.5]), torch.tensor([0.75])

        model = Model()
        policy = AdvisorPolicy(model, top_k=2)
        obs = {"test": np.array([1]), "rift_previews": ({"tile": 15},)}
        mask = np.array([True, True, False, True, True])
        advice = policy.advise(obs, mask, lambda action: action.kind, key=1)
        assert [entry.slot for entry in advice.ranked] == [4, 0]
        denominator = 1 + 2 * np.exp(1) + np.exp(3)
        self.assertAlmostEqual(advice.ranked[0].probability, np.exp(3) / denominator)
        self.assertAlmostEqual(advice.ranked[1].probability, np.exp(1) / denominator)
        assert (advice.value, advice.value_long) == (0.5, 0.75)
        assert advice.sample(SimpleNamespace(random=lambda: 0.4)) == 4
        assert advice.sample(SimpleNamespace(random=lambda: 0.0)) == 0
        assert policy.advise(obs, mask, str, key=1) is advice
        assert model.calls == 1
        assert policy.advise(obs, np.zeros_like(mask), str, key=2) is None

    def test_action_label(self):
        cases = [
            (Action("move", -1, 1), "Move southwest"),
            (Action("pass"), "Pass"),
            (Action("cast", 1, 2), "Zap → (2, 3)"),
            (Action("deploy", 0, 0), "Deploy (1, 1)"),
            (Action("abort_deploy"), "Cancel deployment"),
            (Action("choose_rift", 2, 3), "Choose rift (3, 4)"),
            (Action("reroll_rifts"), "Reroll Rifts"),
            (Action("buy_spell"), "Buy Blink"),
            (Action("buy_upgrade"), "Upgrade Zap · Power"),
            (Action("craft"), "Craft Boots"),
            (Action("shop_done"), "Finish shopping"),
            (Action("shrine_open"), "Open shrine"),
            (Action("shrine_pick"), "Choose Ember"),
            (Action("shrine_prev"), "Previous shrine page"),
            (Action("shrine_next"), "Next shrine page"),
            (Action("shrine_back"), "Back"),
            (Action("component_pick"), "Use Ember"),
            (Action("craft_cancel"), "Cancel crafting"),
        ]
        spell = SimpleNamespace(name="Zap", spell_upgrades=[SimpleNamespace(name="Power")])
        component = SimpleNamespace(name="Ember")
        game = SimpleNamespace(p1=SimpleNamespace(spells=[spell], components=[component]),
                               cur_level=SimpleNamespace(cur_shop=SimpleNamespace(items=[component])),
                               all_player_spells=[SimpleNamespace(name="Blink")],
                               all_player_items=[SimpleNamespace(name="Boots")])
        for action, expected in cases:
            with self.subTest(action=action):
                self.assertEqual(action_label(game, action), expected)
                if action.kind == "cast":
                    self.assertEqual(action_label(game, action, korean=True, translate=lambda name: "벼락"),
                                     "벼락 → (2, 3)")
        for kind, expected in (("shrine_open", "신전 열기"), ("shrine_pick", "선택 잉걸불"),
                               ("shrine_prev", "신전 이전 페이지"), ("shrine_next", "신전 다음 페이지"),
                               ("shrine_back", "뒤로"), ("component_pick", "사용 잉걸불"),
                               ("craft_cancel", "제작 취소"), ("reroll_rifts", "균열 다시 굴리기")):
            with self.subTest(kind=kind):
                self.assertEqual(action_label(game, Action(kind), korean=True, translate=lambda _: "잉걸불"),
                                 expected)


@unittest.skipUnless(os.environ.get("RIFTNET_GAME_DIR"), "requires the installed engine")
class LiveTests(unittest.TestCase):
    def test_start_ranking_preserves_rng_and_native_continuation(self):
        seed = 100003
        config = dict(ANYTIME_CONFIG, shop_gamma=0.999)
        policy = AdvisorPolicy(build(config), top_k=2)
        captured = {}

        def predict(obs, mask):
            random.random()  # Exercise the RNG guard even if this map needs no random targeting.
            assert not obs["rift_previews"]
            spell_id = obs["spell_ids"][0]
            assert np.count_nonzero(obs["spell_ids"]) == 1
            assert obs["player"][-1] == 0  # purchasing the first spell uses the wizard's one SP
            captured[spell_id] = obs, mask
            return None, torch.tensor(-spell_id), torch.tensor(spell_id)

        def run(recommend):
            with HeadlessSession(discover(), pin_unit_hashes=True) as session:
                with patch("riftnet.adapter.buy_starting_spell"):
                    session.reset(seed)
                with session.scope():
                    game, engine = session.game, session.engine
                    names = starting_spell_pool(game)
                    levels_rng = [game.cur_level.random]
                    levels_rng.extend(prop.level_gen_params.random for prop in game.cur_level.props
                                      if isinstance(prop, engine.Level.Portal))

                    def rng_states():
                        return random.getstate(), tuple(rng.getstate() for rng in levels_rng)

                    if recommend:
                        assert game.p1.xp == 1 and not game.p1.spells
                        before = snapshot(game, engine), rng_states()
                        tile = game.cur_level.tiles[game.p1.x][game.p1.y]
                        sprites, anim = tile.sprites, game.p1.Anim
                        tile.sprites = game.p1.Anim = marker = object()
                        try:
                            with patch.object(policy, "predict", predict):
                                work = rank_starting_spells(game, engine, policy, {"Magic Missile": 18.0})
                                while True:
                                    try:
                                        next(work)
                                    except StopIteration as done:
                                        ranking = done.value
                                        break
                                    assert rng_states() == before[1]
                        finally:
                            assert tile.sprites is game.p1.Anim is marker
                            tile.sprites, game.p1.Anim = sprites, anim
                        assert (snapshot(game, engine), rng_states()) == before
                        catalog_ids = {spell.name: i for i, spell in enumerate(game.all_player_spells, 1)}
                        assert tuple(entry.name for entry in ranking) == tuple(reversed(names))
                        assert all(entry.value == catalog_ids[entry.name] for entry in ranking)
                        assert {entry.name: entry.mean_realm for entry in ranking
                                if entry.mean_realm is not None} == {"Magic Missile": 18.0}
                        with (patch("riftnet.advisor_start.starting_spell_pool", return_value=("Magic Missile",)),
                              patch.object(policy, "predict", return_value=(None, torch.tensor(-2.5)))):
                            work = rank_starting_spells(game, engine, policy)
                            with self.assertRaises(StopIteration) as done:
                                while True:
                                    next(work)
                        (fallback,) = done.exception.value
                        assert (fallback.name, fallback.value, fallback.mean_realm) == ("Magic Missile", -2.5, None)
                        assert rng_states() == before[1]

                    buy_starting_spell(game, engine)
                    obs, mask = LiveAdvisorState(game, engine, policy.model).snapshot()
                    if recommend:
                        simulated, simulated_mask = captured[obs["spell_ids"][0]]
                        assert_observation_equal(simulated, obs)
                        np.testing.assert_array_equal(simulated_mask, mask)
                    decision_rng = random.Random(seed)
                    states = [(snapshot(game, engine), rng_states())]
                    with fixed_frame_deadline(engine):
                        for _ in range(140):
                            if game.gameover or game.level_num == 2:
                                break
                            slot = explorer(session, legal_actions(game, engine), decision_rng)
                            session._step(decode(slot))
                            states.append((snapshot(game, engine), rng_states()))
                    assert game.level_num == 2
                    return states

        assert run(False) == run(True)

    def test_live_observation_parity(self):
        model = build(ANYTIME_CONFIG)
        options = dict(ANYTIME_FLAGS, max_steps=240, until_realm=None, observe_prior_weight=True,
                       build=PRIOR_BUILDS["summoner"], prior_weight=0.0)
        with RiftEnv(**options) as env:
            native_reset = env.session.reset

            def funded_reset(seed):
                native_reset(seed)
                with env.session.scope():
                    fund_anytime_game(env.session.game)

            seed = 100003
            with patch.object(env.session, "reset", funded_reset):
                observation, info = env.reset(seed=seed)
            game, engine = env.session.game, env.session.engine
            live = LiveAdvisorState(game, engine, model)
            rng = random.Random(seed)
            seen = set()
            for index in range(200):
                with env.session.scope():
                    actual, mask = live.snapshot()
                assert_observation_equal(actual, observation)
                np.testing.assert_array_equal(mask, info["action_mask"])
                assert all(info[name] == count for name, count in live._counts.items())
                assert live._rift_choices == info["rift_choices"]
                assert not live.shop_moment
                if game.level_num > 1 or not mask.any():
                    break

                legal = tuple(np.flatnonzero(mask).tolist())
                if index < len(ANYTIME_STEPS):
                    slot = anytime_decision(game, mask, ANYTIME_STEPS[index], rng)
                elif live.phase == "deploy":
                    if "abort_deploy" not in seen:
                        slot = ABORT_DEPLOY
                    elif "deployment_shop" not in seen and any(decode(s).kind == "buy_spell" for s in legal):
                        slot = rng.choice([s for s in legal if decode(s).kind == "buy_spell"])
                        seen.add("deployment_shop")
                    else:
                        slot = rng.choice([s for s in legal if decode(s).kind == "deploy"])
                elif live.phase in ("rift", "shrine"):
                    slot = (rng.choice(legal) if live.phase == "rift"
                            else anytime_decision(game, mask, ("shrine_back", None), rng))
                elif index < len(ANYTIME_STEPS) + 4:
                    slot = rng.choice([s for s in legal if decode(s).kind in ("move", "cast", "pass")])
                else:
                    # Use the explorer to reach rift selection and deployment after the random turns.
                    slot = explorer(env.session, legal, rng, chosen_rift=live.chosen_rift)
                    if slot not in legal:
                        slot = rng.choice(legal)
                action = decode(slot)
                seen.add(action.kind)
                observation, _, _, truncated, info = env.step(slot)
                assert not truncated
                live.note_action(action)
            assert {kind for kind, _ in ANYTIME_STEPS} | {
                "move", "cast", "choose_rift", "deploy", "abort_deploy", "deployment_shop"
            } <= seen, seen
            assert game.level_num == 2

    def test_legacy_live_observation_parity(self):
        model = build(dict(width=8, distance_maps=True, monster_info=True, portal_info=True, auto_preview=True,
                           rift_choice=True, build_choice=True, full_info=True, prior_mix=0.5))
        env = RiftEnv(max_steps=200, until_realm=None, build_choice=True, full_info=True, auto_spend=True,
                      rift_choice=True, auto_preview=True, portal_info=True, monster_info=True, distance_maps=True,
                      observe_prior_weight=True, prior_weight=0.0)
        seen = set()
        native_reset = env.session.reset

        def funded_reset(seed):
            native_reset(seed)
            env.session.game.p1.xp += 5

        try:
            for seed in (100003, 100004, 100007):
                with patch.object(env.session, "reset", funded_reset):
                    obs, info = env.reset(seed=seed)
                game, engine = env.session.game, env.session.engine
                live = LiveAdvisorState(game, engine, model)
                rng = random.Random(seed)
                aborted = False

                for step in range(180):
                    with env.session.scope():
                        actual, mask = live.snapshot()
                    assert_observation_equal(actual, obs)
                    np.testing.assert_array_equal(mask, info["action_mask"])
                    assert all(info[name] == count for name, count in live._counts.items())
                    assert live._rift_choices == info["rift_choices"]
                    legal = tuple(map(int, np.flatnonzero(mask)))
                    if not legal:
                        break

                    phase = live.phase
                    if phase == "deploy":
                        # Exercise both branches, with random legal tiles on actual deployment.
                        slot = ABORT_DEPLOY if not aborted and ABORT_DEPLOY in legal else rng.choice(
                            [slot for slot in legal if slot != ABORT_DEPLOY])
                        aborted |= slot == ABORT_DEPLOY
                    elif phase == "combat" and seed != 100003 and PASS_SLOT in legal and "pass" not in seen:
                        slot = PASS_SLOT
                    elif phase == "shop" and seed == 100003:
                        slot = next(slot for slot in legal if decode(slot).kind == "shop_done")
                    elif phase == "travel" or (phase == "combat" and seed == 100003 and game.level_num == 1):
                        # Guarantee a trajectory through clear, rift choice and realm 2.
                        slot = explorer(env.session, legal, rng, chosen_rift=live.chosen_rift)
                    else:
                        slot = rng.choice(legal)
                    action = decode(slot)
                    seen.add(action.kind)
                    after_shop = None
                    if action.kind == "shop_done":
                        # The GUI's never-blocking play view must be the env's state after shop_done.
                        with env.session.scope():
                            after_shop = live.snapshot(False)
                    obs, _, terminated, truncated, info = env.step(slot)
                    live.note_action(action)
                    if after_shop is not None and not (terminated or truncated):
                        assert_observation_equal(after_shop[0], obs)
                        np.testing.assert_array_equal(after_shop[1], info["action_mask"])
                        seen.add("play_view_after_shop")
                    if terminated or truncated:
                        break
                    if game.level_num > 1 and step > 80:
                        break
            assert {"move", "cast", "pass", "deploy", "abort_deploy", "choose_rift", "shop_done",
                    "play_view_after_shop"} <= seen, seen
            assert seen.intersection({"buy_spell", "buy_upgrade", "craft"})
        finally:
            env.close()

    def test_prior_weight_defaults_and_override(self):
        installation = discover()
        mixed_model = build(ANYTIME_CONFIG)
        legacy_model = build(dict(ANYTIME_CONFIG, prior_mix=0.0))
        with HeadlessSession(installation) as session:
            session.reset(100003)
            game, engine = session.game, session.engine
            with session.scope():
                game.p1.xp = 5
            live_mixed = LiveAdvisorState(game, engine, mixed_model)
            self.assertEqual(live_mixed.prior_weight, 0.0)
            obs_m, _ = live_mixed.snapshot()
            self.assertEqual(obs_m["shop_state"][-1], 0.0)
            self.assertEqual(np.count_nonzero(obs_m["shop_items"][:, -1]), 0)

            live_legacy = LiveAdvisorState(game, engine, legacy_model)
            self.assertEqual(live_legacy.prior_weight, 1.0)
            obs_l, _ = live_legacy.snapshot()
            self.assertGreater(np.count_nonzero(obs_l["shop_items"][:, -1]), 0)

            live_override = LiveAdvisorState(game, engine, mixed_model, prior_weight=0.5)
            self.assertEqual(live_override.prior_weight, 0.5)
            obs_o, _ = live_override.snapshot()
            self.assertEqual(obs_o["shop_state"][-1], np.float32(0.5))
            self.assertGreater(np.count_nonzero(obs_o["shop_items"][:, -1]), 0)

            with self.assertRaisesRegex(ValueError, "prior_weight"):
                LiveAdvisorState(game, engine, mixed_model, prior_weight=1.5)

    def test_advisor_offscreen_translates_actions_and_leaves_install_untouched(self):
        root = Path(__file__).resolve().parents[1]
        script = Path(__file__).with_name("advisor_gui_scenario.py")
        # Fresh process so pygame can load its SDL library before tcod on Windows.
        env = dict(os.environ, PYGAME_HIDE_SUPPORT_PROMPT="1", SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
        subprocess.run([sys.executable, str(script)], cwd=root, env=env, check=True, timeout=120)
