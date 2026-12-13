import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from riftnet import baseline, cli, exam_bank
from riftnet.adapter import SUMMONER_BUILD
from riftnet.env import RiftEnv, observation_space
from riftnet.install import discover
from riftnet.ppo import Config, _Sampler, _advantages, build, load_into
from dataclasses import asdict


class LongCreditTests(unittest.TestCase):
    def test_gae_respects_episode_boundaries_and_both_bootstraps(self):
        gamma, lam = 0.5, 0.5
        base_rewards = torch.tensor([[0., -1., 4.], [0., 1., 2.]])
        # The last transition of the second game hits the time limit with a final value of 8.
        rewards = base_rewards.clone()
        rewards[1, 2] += gamma * 8.
        values = torch.ones_like(rewards)
        dones = torch.tensor([[0., 1., 0.], [0., 0., 1.]])
        # The first game continues past the segment. The second starts a new episode here.
        next_values = torch.tensor([2., 50.])
        actual = _advantages(rewards, values, dones, next_values, gamma, lam)
        expected = torch.tensor([[-1., -2., 4.], [-0.0625, 1.75, 5.]])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_checkpoint_growth_exact_including_trained_shop_logits(self):
        config = asdict(Config(width=8, build_choice=True, rift_choice=True, portal_info=True))
        old = build(config)
        with torch.no_grad():
            old.shop_head.weight.normal_()
        grown = build(dict(config, prior_mix=0.5, shop_gamma=0.999))
        load_into(grown, old.state_dict())
        space = observation_space(distance_maps=True, monster_info=False, portal_info=True,
                                  build_choice=True, rift_choice=True)
        obs = {key: torch.as_tensor(np.stack([field.sample(), field.sample()]))
               for key, field in space.items()}
        new_obs = dict(obs, shop_state=torch.cat((obs["shop_state"], torch.ones(2, 1)), dim=1))
        with torch.no_grad():
            logits, value, long = grown(new_obs, include_long=True)
            for actual, expected in zip((logits, value), old(obs)):
                self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))
            self.assertEqual(long.count_nonzero().item(), 0)
        grown(new_obs, include_long=True)[0].sum().backward()
        self.assertGreater(grown.shop_weight_context.weight.grad.abs().sum().item(), 0)

    def test_sampler_returns_long_values_and_truncation_tails(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build(asdict(Config(width=8, build_choice=True, prior_mix=0.5, shop_gamma=0.999))).to(device)
        with torch.no_grad():
            model.value_long.weight.normal_()
            model.value_long.bias.fill_(2.)
        space = observation_space(distance_maps=True, monster_info=False, portal_info=False,
                                  build_choice=True, observe_prior_weight=True)
        rows = [space.sample() for _ in range(3)]
        tails = rows[1:]
        mask = np.ones(model({k: torch.as_tensor(v[None], device=device) for k, v in rows[0].items()})[0].shape[1],
                       dtype=bool)
        sampler = _Sampler(model, 4, device, rows[0], len(mask))
        _, _, value, long, tail_value, tail_long = sampler(rows, [mask] * len(rows), tails)
        with torch.no_grad():
            for inputs, values in ((rows, (value, long)), (tails, (tail_value, tail_long))):
                batch = {key: torch.as_tensor(np.stack([row[key] for row in inputs]), device=device)
                         for key in space.spaces}
                expected = model(batch, include_long=True)[1:]
                for actual, target in zip(values, expected):
                    np.testing.assert_allclose(actual, target.cpu().numpy(), atol=1e-5)
        self.assertEqual(len(sampler(rows, [mask] * len(rows))), 4)
        self.assertTrue(all(len(part) == 0 for part in sampler(rows, [mask] * len(rows), [])[-2:]))

    def test_baseline_cli_passes_zero_override(self):
        with patch("riftnet.cli.discover"), patch("riftnet.baseline.evaluate", return_value={}) as evaluate, \
                patch("riftnet.settings.read_checkpoint_config", return_value={}):
            cli.main(["baseline", "--policy", "ppo", "--checkpoint", "model.pt", "--prior-weight", "0"])
        self.assertEqual(evaluate.call_args.kwargs["prior_weight"], 0.)


@unittest.skipUnless(os.environ.get("RIFTNET_GAME_DIR"), "set RIFTNET_GAME_DIR for engine integration tests")
class PriorMixTests(unittest.TestCase):
    def make_env(self, **kwargs):
        env = RiftEnv(build_choice=True, **kwargs)
        self.addCleanup(env.close)
        return env

    def test_seeded_episode_weights_scale_prior_column(self):
        mixed = self.make_env(prior_mix=0.5)
        plain = self.make_env()
        probs = []
        for seed in (0, 2, 3, 4, 11):
            a, _ = mixed.reset(seed=seed)
            b, _ = plain.reset(seed=seed)
            rng = np.random.default_rng(seed)
            weight = rng.random() if rng.random() < 0.5 else 1.
            probs.append(weight)
            self.assertEqual(a["shop_state"][-1], np.float32(weight))
            np.testing.assert_array_equal(a["shop_state"][:-1], b["shop_state"])
            np.testing.assert_allclose(a["shop_items"][:, -1], b["shop_items"][:, -1] * weight)
            repeat, _ = mixed.reset(seed=seed)
            np.testing.assert_array_equal(a["shop_state"], repeat["shop_state"])
            np.testing.assert_array_equal(a["shop_items"], repeat["shop_items"])
        self.assertIn(1., probs)
        self.assertTrue(any(w < 1. for w in probs))

    def test_baseline_worker_uses_override_with_old_and_mixed_layouts(self):
        for mix in (0., 1.):
            with self.subTest(mix=mix), TemporaryDirectory(dir=Path("artifacts")) as directory:
                config = asdict(Config(width=8, build_choice=True, prior_mix=mix))
                path = Path(directory) / "model.pt"
                torch.save({"config": config, "model": build(config).state_dict()}, path)
                with patch.object(baseline, "_env"), patch.object(baseline, "_model"), patch.object(
                    baseline, "_comparison_env"
                ), patch("torch.set_num_threads"):
                    baseline._init_worker(str(discover().path), 200, str(path), prior_weight=0.)
                    try:
                        obs, info = baseline._env.reset(seed=0)
                        self.assertEqual(baseline._env.prior_weight, 0.)
                        self.assertEqual(np.count_nonzero(obs["shop_items"][:, -1]), 0)
                        if mix:
                            self.assertEqual(obs["shop_state"][-1], 0.)
                        slots = tuple(np.flatnonzero(info["action_mask"]))
                        self.assertIn(baseline._ppo_slot(obs, slots, random.Random(0)), slots)
                    finally:
                        baseline._env.close()

    def test_random_legal_rollout_with_all_options(self):
        env = self.make_env(prior_mix=1., rift_choice=True, auto_preview=True, portal_info=True,
                            monster_info=True, distance_maps=True, until_realm=None, auto_spend=True)
        model = build(asdict(Config(width=8, prior_mix=1., shop_gamma=0.999,
                                   build_choice=True, rift_choice=True, portal_info=True, monster_info=True)))
        rng = random.Random(93)
        obs, info = env.reset(seed=100003)
        for step in range(100):
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(obs["shop_state"][-1], np.float32(env.prior_weight))
            if step % 25 == 0:
                with torch.no_grad():
                    logits, value, long = model({key: torch.as_tensor(v[None]) for key, v in obs.items()},
                                                include_long=True)
                self.assertEqual(logits.shape[1], len(info["action_mask"]))
                self.assertTrue(torch.isfinite(value).all())
                self.assertTrue(torch.isfinite(long).all())
            action = rng.choice(np.flatnonzero(info["action_mask"]))
            obs, _, terminated, truncated, info = env.step(action)
            self.assertIn("base_reward", info)
            if terminated or truncated:
                obs, info = env.reset(seed=100004 + step)

    def test_baseline_and_exam_workers_default_to_zero_prior_for_mixed_checkpoints(self):
        for mix, expected_weight in ((0.5, 0.0), (0.0, 1.0)):
            with self.subTest(mix=mix), TemporaryDirectory(dir=Path("artifacts")) as directory:
                config = asdict(Config(width=8, build_choice=True, prior_build="summoner", prior_mix=mix))
                path = Path(directory) / "model.pt"
                torch.save({"config": config, "model": build(config).state_dict()}, path)
                with patch.object(baseline, "_env"), patch.object(baseline, "_model"), patch.object(
                    baseline, "_comparison_env"
                ), patch("torch.set_num_threads"):
                    baseline._init_worker(str(discover().path), 200, str(path))
                    try:
                        obs, _ = baseline._env.reset(seed=0)
                        self.assertEqual(baseline._env.prior_weight, expected_weight)
                        if expected_weight == 0.0:
                            self.assertEqual(np.count_nonzero(obs["shop_items"][:, -1]), 0)
                            self.assertEqual(obs["shop_state"][-1], 0.0)
                    finally:
                        baseline._env.close()

                if mix:
                    profile = {"model": {**exam_bank.MODEL_PROFILE, "monster_info": False, "portal_info": False,
                                         "rift_choice": False, "rift_reroll": False, "full_info": False,
                                         "shop_anytime": False, "shrines": False, "craft_choice": False},
                               "play": {**exam_bank.PLAY_PROFILE, "start_spell": None}}
                    with patch.object(baseline, "_env"), patch.object(baseline, "_model"), patch.object(
                        baseline, "_comparison_env"
                    ), patch("torch.set_num_threads"):
                        env = exam_bank.init_policy(str(discover().path), str(path), 120, profile)
                        try:
                            obs, _ = env.reset(seed=0)
                            self.assertEqual(env.prior_weight, 0.0)
                            self.assertEqual(obs["shop_state"][-1], 0.0)
                        finally:
                            env.close()

    def test_fixed_zero_prior_weight_stays_zero_with_prior_mix(self):
        env = self.make_env(build=SUMMONER_BUILD, prior_mix=0.5, prior_weight=0.0)
        for seed in (0, 1, 2, 5):
            obs, _ = env.reset(seed=seed)
            self.assertEqual(env.prior_weight, 0.0)
            self.assertEqual(obs["shop_state"][-1], 0.0)
            self.assertEqual(np.count_nonzero(obs["shop_items"][:, -1]), 0)

