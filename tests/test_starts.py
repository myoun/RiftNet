import contextlib
from dataclasses import asdict
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from riftnet import baseline
from riftnet.adapter import PASS_SLOT, SHOP_DONE, starting_spell_pool
from riftnet.cli import main
from riftnet.env import RiftEnv
from riftnet.install import discover
from riftnet.ppo import Config, build
from riftnet.replay import compare, play, record


STARTS = {
    "Blood Bullet", "Death Bolt", "Dragon Claw", "Fireball", "Icicle", "Lifedrain",
    "Lightning Bolt", "Magic Missile", "Poison Sting", "Summon Blade", "Wolf",
}


@unittest.skipUnless(os.environ.get("RIFTNET_GAME_DIR"), "set RIFTNET_GAME_DIR for engine integration tests")
class StartTests(unittest.TestCase):
    def env(self, **options):
        env = RiftEnv(**options)
        self.addCleanup(env.close)
        return env

    def test_named_and_default_start(self):
        default = self.env()
        named = self.env(start_spell="Magic Missile")
        default_obs, default_info = default.reset(seed=17)
        named_obs, named_info = named.reset(seed=17)
        self.assertNotIn("start_spell", default_info)
        self.assertEqual(named_info["start_spell"], "Magic Missile")
        for key, value in default_obs.items():
            np.testing.assert_array_equal(value, named_obs[key])
        self.assertEqual(default.session._rng, named.session._rng)
        obs, info = self.env(start_spell="Wolf").reset(seed=17)
        self.assertEqual(info["start_spell"], "Wolf")
        self.assertNotEqual(obs["spell_ids"][0], default_obs["spell_ids"][0])

    def test_engine_pool_and_random_seed(self):
        env = self.env(start_spell="random")
        _, first = env.reset(seed=2)
        _, second = env.reset(seed=2)
        self.assertEqual(first["start_spell"], second["start_spell"])
        fixed = self.env(start_spell=first["start_spell"])
        fixed.reset(seed=2)
        self.assertEqual(fixed.session._rng, env.session._rng)
        seen = set()

        def capture(game):
            seen.update(starting_spell_pool(game))
            return "Wolf"

        env.session.reset(2, start_spell=capture)
        self.assertEqual(seen, STARTS)
        override = self.env(start_spell="random", start_pool=["Wolf", "Fireball"])
        for seed in range(4):
            self.assertIn(override.reset(seed=seed)[1]["start_spell"], {"Wolf", "Fireball"})

    def test_forced_buys_wait_for_sp_and_skip_policy_budget(self):
        env = self.env(build_choice=True, forced_prob=1, forced_max=3)
        deferral_and_buys = []
        for _ in range(2):
            _, info = env.reset(seed=8)
            self.assertEqual(info["forced_buys"], [])
            remaining = env._forced_remaining
            self.assertIn(remaining, range(1, 4))
            game = env.session.game
            game.p1.xp = 1
            with env.session.scope():
                env._open_shop()
            self.assertEqual(len(env.forced_buys), 1)
            self.assertEqual(env._forced_remaining, remaining - 1)
            game.p1.xp = 30
            with env.session.scope():
                env._open_shop()
            env._update_mask()
            info = env._info()
            bought = info["forced_buys"]
            self.assertEqual(len(bought), remaining)
            self.assertEqual(len(set(bought)), remaining)
            self.assertEqual(bought, [spell.name for spell in game.p1.spells[1:]])
            self.assertEqual((info["steps"], info["spells_bought"], env._shop_actions), (0, 0, 0))
            _, reward, _, _, info = env.step(SHOP_DONE)
            self.assertEqual((reward, info["steps"], info["spells_bought"]), (0, 0, 0))
            self.assertTrue(info["action_mask"][PASS_SLOT])
            deferral_and_buys.append(bought)
        self.assertEqual(*deferral_and_buys)

    def test_forced_requires_build_choice(self):
        for options in ({"forced_prob": 0.1}, {"forced_max": 1}):
            with self.assertRaisesRegex(ValueError, "build_choice"):
                RiftEnv(**options)

    def test_headless_replay_with_forced_buy(self):
        installation = discover()
        trace = record(installation, 1, 200, start_spell="Death Bolt", build_choice=True, forced_prob=1)
        self.assertEqual(trace["start_spell"], "Death Bolt")
        self.assertTrue(any(step["action"]["kind"] == "buy_spell" for step in trace["steps"]))
        self.assertTrue(compare(trace, play(installation, trace))["matched"])

    def test_baseline_all_and_training_options_are_opt_in(self):
        config = asdict(Config(width=8, distance_maps=False, build_choice=True,
                               start_spell="Wolf", forced_prob=1, forced_max=1))
        model = build(config)
        with TemporaryDirectory(dir=Path.cwd()) as directory:
            checkpoint = Path(directory) / "model.pt"
            report_path = Path(directory) / "report.json"
            torch.save({"config": config, "model": model.state_dict()}, checkpoint)
            with patch("riftnet.env.RiftEnv") as make_env, patch("torch.set_num_threads"), patch.multiple(
                baseline, _env=None, _comparison_env=None, _model=None
            ):
                baseline._init_worker(str(discover().path), 1, str(checkpoint))
                self.assertEqual(make_env.call_args.kwargs["forced_prob"], 0.0)
                self.assertEqual(make_env.call_args.kwargs["forced_max"], 3)
            args = ["baseline", "--policy", "ppo", "--checkpoint", str(checkpoint), "--count", "2",
                    "--max-steps", "1", "--jobs", "2", "--out", str(report_path)]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(args), 0)
                default = json.loads(report_path.read_text(encoding="utf-8"))
                self.assertEqual(main([*args, "--start-spell", "all"]), 0)
            all_starts = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual({row["start_spell"] for row in default["episodes"]}, {"Magic Missile"})
            self.assertTrue(all(not row["forced_buys"] for row in default["episodes"]))
            summary = all_starts["policies"]["ppo"]
            self.assertEqual(set(summary["by_start_spell"]), STARTS)
            self.assertEqual(summary["episodes"], 22)
            self.assertEqual(summary["by_start_spell"]["Wolf"]["final_realms"], {"1": 2})
            self.assertTrue(all_starts["seed_mode"])
            self.assertEqual(len(all_starts["seed_mode_codes"]), 2)
            expected_codes = set(all_starts["seed_mode_codes"])
            for spell in STARTS:
                self.assertEqual({row["seed"] for row in all_starts["episodes"] if row["start_spell"] == spell},
                                 expected_codes)
