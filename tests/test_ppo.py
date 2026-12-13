import importlib.util
import multiprocessing as mp
import os
import random
import struct
import unittest

import numpy as np

from riftnet.adapter import (ABORT_DEPLOY, ACTION_COUNT, CAST_OFFSET, DEPLOY_OFFSET, LEVEL_SIZE, MAX_SPELLS, MOVES, PASS_SLOT,
                             TILES, action_slot)
from riftnet.env import BOARD_CHANNELS, PLAYER_FEATURES, SPELL_FEATURES, RiftEnv
from riftnet.replay import _heuristic


@unittest.skipUnless(importlib.util.find_spec("torch"), "install the train extra for PPO tests")
class SpatialPolicyTests(unittest.TestCase):
    def setUp(self):
        import torch
        from riftnet.ppo import SpatialPolicy

        torch.manual_seed(0)
        self.torch = torch
        self.model = SpatialPolicy(width=16, depth=2)

    def _obs(self, batch=2):
        torch = self.torch
        board = torch.zeros(batch, len(BOARD_CHANNELS), LEVEL_SIZE, LEVEL_SIZE)
        board[:, BOARD_CHANNELS.index("player"), 5, 7] = 1  # y=5, x=7
        spells = torch.zeros(batch, MAX_SPELLS, len(SPELL_FEATURES))
        spells[:, :3] = torch.rand(batch, 3, len(SPELL_FEATURES))
        spells[:, :3, 0] = 1
        ids = torch.zeros(batch, MAX_SPELLS, dtype=torch.long)
        ids[:, :3] = torch.tensor([5, 17, 42])
        return {"board": board, "player": torch.zeros(batch, len(PLAYER_FEATURES)), "spells": spells,
                "spell_ids": ids}

    def test_logits_cover_every_slot_and_masking_is_exact(self):
        obs = self._obs()
        logits, value = self.model(obs)
        self.assertEqual(tuple(logits.shape), (2, ABORT_DEPLOY))
        self.assertEqual(tuple(value.shape), (2,))
        mask = self.torch.zeros(2, ABORT_DEPLOY, dtype=self.torch.bool)
        mask[:, [0, PASS_SLOT, CAST_OFFSET + 40, CAST_OFFSET + 2 * TILES + 7]] = True
        dist, _ = self.model.distribution(obs, mask)
        samples = dist.sample((500,))
        self.assertTrue(mask.gather(1, samples.T).all())

    def test_cast_logit_is_spell_query_dotted_with_target_tile(self):
        torch, model = self.torch, self.model
        captured = {}
        model.mix.register_forward_hook(lambda module, args, out: captured.__setitem__("h", torch.relu(out)))
        model.spell_query.register_forward_hook(lambda module, args, out: captured.__setitem__("q", out))
        logits, _ = model(self._obs(batch=1))
        flat, query = captured["h"].flatten(2)[0], captured["q"][0]
        for spell, (x, y) in ((0, (11, 3)), (2, (0, 17))):
            tile = y * LEVEL_SIZE + x
            expected = query[spell, :-1] @ flat[:, tile] / model.width ** 0.5 + query[spell, -1]
            self.assertAlmostEqual(logits[0, CAST_OFFSET + spell * TILES + tile].item(), expected.item(), places=4)

    def test_move_and_deploy_logits_read_their_tiles(self):
        tile_logits = self.torch.arange(TILES, dtype=self.torch.float32)
        self.model.tile_heads.forward = lambda h: tile_logits.view(1, 1, LEVEL_SIZE, LEVEL_SIZE).expand(1, 2, -1, -1)
        logits, _ = self.model(self._obs(batch=1))
        for slot, (dx, dy) in enumerate(MOVES):
            self.assertEqual(logits[0, slot].item(), (5 + dy) * LEVEL_SIZE + 7 + dx)
        self.assertEqual(logits[0, DEPLOY_OFFSET + 3 * LEVEL_SIZE + 11].item(), 3 * LEVEL_SIZE + 11)

    def test_grown_model_starts_as_the_checkpoint(self):
        from riftnet.env import DISTANCE_CHANNELS
        from riftnet.ppo import SpatialPolicy, load_into

        torch = self.torch
        obs = self._obs(batch=2)
        obs["distance"] = torch.rand(2, len(DISTANCE_CHANNELS), LEVEL_SIZE, LEVEL_SIZE)
        old_logits, old_value = self.model(obs)
        for options in ({"distance": True},):
            grown = SpatialPolicy(width=16, depth=2, **options)
            load_into(grown, self.model.state_dict())
            logits, value = grown(obs)
            torch.testing.assert_close(logits, old_logits)
            torch.testing.assert_close(value, old_value)
            self.assertEqual(len(grown.obs_keys), 5 if options.get("distance") else 4)

    def test_sampler_matches_eager_policy_and_follows_weight_updates(self):
        from riftnet.ppo import SpatialPolicy, _Sampler

        torch = self.torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = self.model.to(device).eval()
        obs = self._obs(batch=3)
        obs["board"][1, BOARD_CHANNELS.index("enemy"), 2, 2] = 1  # make the rows differ
        rows = [{key: value[i].numpy() for key, value in obs.items()} for i in range(3)]
        masks = np.zeros((3, ABORT_DEPLOY), dtype=bool)
        masks[:, [0, 3, PASS_SLOT, CAST_OFFSET + 40]] = True
        masks[2, CAST_OFFSET + 2 * TILES + 7] = True
        sampler = _Sampler(model, 4, device, rows[0], ABORT_DEPLOY)  # one padding row

        def check():
            actions, logps, values = sampler(rows, list(masks))
            self.assertTrue(masks[np.arange(3), actions].all())
            with torch.no_grad():
                eager = {key: value.to(device) for key, value in obs.items()}
                dist, expected = model.distribution(eager, torch.as_tensor(masks, device=device))
                expected_logp = dist.log_prob(torch.as_tensor(actions, device=device))
            np.testing.assert_allclose(logps, expected_logp.cpu().numpy(), atol=1e-4)
            np.testing.assert_allclose(values, expected.cpu().numpy(), atol=1e-4)

        check()
        model.load_state_dict(SpatialPolicy(width=16, depth=2).state_dict())  # in place, as the learner does
        check()

    def test_sampler_matches_legacy_staging_with_fixed_rng(self):
        from riftnet.env import observation_space
        from riftnet.ppo import SpatialPolicy, _Sampler

        torch = self.torch
        options = dict(distance_maps=True, monster_info=True, portal_info=True)
        space = observation_space(**options)
        rng = np.random.default_rng(19)
        rows = [{key: (rng.random(field.shape) * 5).astype(field.dtype)
                 for key, field in space.spaces.items()} for _ in range(3)]
        masks = rng.random((3, ACTION_COUNT)) > 0.95
        tails = rows[1:]
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in map(torch.device, devices):
            with self.subTest(device=device), torch.no_grad():
                model = SpatialPolicy(width=16, depth=2, distance=True, monster_info=True,
                                      portal_info=True).to(device).eval()
                sampler = _Sampler(model, 4, device, rows[0], ACTION_COUNT)
                if device.type == "cuda":
                    self.assertIsNotNone(sampler.graph)
                with sampler._scope():
                    for key, target in sampler.inputs.items():
                        target[:3].copy_(torch.from_numpy(np.stack([row[key] for row in rows])))
                    sampler.mask[:3].copy_(torch.from_numpy(masks))
                    sampler.mask[3:] = False
                    torch.manual_seed(81)
                    if sampler.graph is None:
                        expected = sampler._sample().numpy()
                    else:
                        sampler.graph.replay()
                        expected = sampler.out.cpu().numpy()
                    tail_input = {key: torch.as_tensor(np.stack([row[key] for row in tails]), device=device)
                                  for key in sampler.inputs}
                    expected_tail = model(tail_input)[1].cpu().numpy()
                torch.manual_seed(81)
                actions, logps, values, tail_values = sampler(rows, list(masks), tails)
                np.testing.assert_array_equal(actions, expected[:3].astype(np.int64))
                np.testing.assert_array_equal(logps, expected[4:7])
                np.testing.assert_array_equal(values, expected[8:11])
                np.testing.assert_array_equal(tail_values, expected_tail)

    def test_monster_and_portal_growth_preserves_legacy_logits_exactly(self):
        from riftnet.env import DISTANCE_CHANNELS, PORTAL_FEATURES, UNIT_FEATURES
        from riftnet.ppo import SpatialPolicy, load_into

        torch = self.torch
        shape = (2, LEVEL_SIZE, LEVEL_SIZE)
        obs = self._obs()
        obs.update(distance=torch.rand(2, len(DISTANCE_CHANNELS), *shape[1:]),
                   unit_ids=torch.randint(0, 2048, shape),
                   units=torch.rand(2, len(UNIT_FEATURES), *shape[1:]),
                   portal_ids=torch.randint(0, 2048, (2, *shape)),
                   portals=torch.rand(2, len(PORTAL_FEATURES), *shape[1:]))
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            with self.subTest(device=device), torch.no_grad():
                row = {key: value.to(device) for key, value in obs.items()}
                old = SpatialPolicy(width=16, depth=2, distance=True).to(device)
                logits, value = old(row)
                for monsters, portals in ((True, False), (False, True), (True, True)):
                    grown = SpatialPolicy(width=16, depth=2, distance=True, monster_info=monsters,
                                          portal_info=portals).to(device)
                    load_into(grown, old.state_dict())
                    new_logits, new_value = grown(row)
                    self.assertTrue(torch.equal(new_logits[:, :ABORT_DEPLOY], logits))
                    self.assertTrue(torch.equal(new_value, value))
                    self.assertEqual(new_logits.shape[1], ACTION_COUNT if portals else ABORT_DEPLOY)
                    if portals:
                        self.assertTrue((new_logits[:, ABORT_DEPLOY] == -2).all())


class DistanceMapTests(unittest.TestCase):
    def test_walks_around_walls_and_marks_unreachable(self):
        from riftnet.env import FAR_DISTANCE, distance_maps

        walkable = np.ones((5, 6), dtype=bool)
        walkable[:4, 2] = False  # wall at x=2 for y=0..3, gap at y=4 (arrays are [y, x])
        goals = np.zeros((2, 5, 6), dtype=bool)
        goals[0, 0, 0] = True    # goal kind 0 at (x=0, y=0); kind 1 has no goal
        steps = distance_maps(walkable, goals) * FAR_DISTANCE
        self.assertEqual(steps[0, 0, 0], 0)
        self.assertEqual(steps[0, 1, 1], 1)      # diagonal step
        # (0,0) -> (1,1) (1,2) (1,3) -> gap (2,4) -> (3,3) (3,2) (3,1) (3,0): 8 steps, not 3
        self.assertEqual(steps[0, 0, 3], 8)
        self.assertEqual(steps[0, 0, 2], FAR_DISTANCE)  # wall tile itself is never entered
        self.assertTrue((steps[1] == FAR_DISTANCE).all())


@unittest.skipUnless(os.environ.get("RIFTNET_GAME_DIR"), "set RIFTNET_GAME_DIR for engine integration tests")
class ShapingIntegrationTests(unittest.TestCase):
    def test_shaping_telescopes_and_base_reward_is_unchanged(self):
        plain, shaped = RiftEnv(), RiftEnv(shaping=True, gamma=1.0)
        try:
            for env in (plain, shaped):
                env.reset(seed=100003)
            phi0 = shaped._potential
            rng_plain, rng_shaped = random.Random(1), random.Random(1)
            shaping = 0.0
            while True:
                slots = tuple(map(int, np.flatnonzero(plain.action_masks())))
                slot = action_slot(_heuristic(plain.session, slots, rng_plain))
                self.assertEqual(slot, action_slot(_heuristic(shaped.session, slots, rng_shaped)))
                _, base, terminated, truncated, plain_info = plain.step(slot)
                _, reward, *_, info = shaped.step(slot)
                self.assertEqual(info["base_reward"], base)
                self.assertEqual(plain_info["base_reward"], base)
                shaping += reward - base
                if terminated or truncated:
                    break
            self.assertTrue(terminated)
            self.assertAlmostEqual(shaping, -phi0, places=9)
        finally:
            plain.close()
            shaped.close()


    @unittest.skipUnless(importlib.util.find_spec("torch"), "install the train extra for PPO tests")
    def test_shared_actor_matches_direct_games_byte_for_byte(self):
        from riftnet.ppo import _ObservationSlot, _actor

        def assert_bytes(actual, expected):
            self.assertEqual(actual.shape, expected.shape)
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertEqual(actual.tobytes(), expected.tobytes())

        def assert_observation(actual, expected):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                with self.subTest(key=key):
                    assert_bytes(actual[key], expected[key])

        def receive(conn):
            self.assertTrue(conn.poll(30), "actor did not respond")
            result = conn.recv()
            if isinstance(result, tuple):
                self.fail(result[1])
            return result

        context = mp.get_context("spawn")
        for max_steps, expected_outcome in ((3, "step_limit"), (200, "death")):
            with self.subTest(outcome=expected_outcome):
                seed = 42
                kwargs = dict(max_steps=max_steps, until_realm=None, shaping=True, auto_spend=True,
                              distance_maps=True, monster_info=True, portal_info=True)
                env = RiftEnv(**kwargs)
                slot = _ObservationSlot(env.observation_space, env.action_space.n)
                parent, child = context.Pipe()
                actor = context.Process(target=_actor, args=(child, None, kwargs, seed, slot.memory.name))
                try:
                    actor.start()
                    child.close()
                    reseed = np.random.default_rng(seed)
                    expected, info = env.reset(seed=seed)
                    self.assertIsNone(receive(parent))
                    assert_observation(slot.observation, expected)
                    assert_bytes(slot.mask, info["action_mask"])
                    outcome = None
                    for length in range(1, max_steps + 2):
                        parent.send(PASS_SLOT)
                        expected, reward, terminated, truncated, info = env.step(PASS_SLOT)
                        result = receive(parent)
                        self.assertEqual(struct.pack("d", result["reward"]), struct.pack("d", reward))
                        self.assertEqual(result["terminated"], terminated)
                        self.assertEqual(result["truncated"], truncated)
                        self.assertEqual(result["done"], terminated or truncated)
                        for key in ("cast", "cast_on_enemy"):
                            self.assertEqual(result[key], info[key])
                        if result["done"]:
                            if truncated:
                                assert_observation(slot.final_obs, expected)
                            for key in ("outcome", "realm", "level_cleared"):
                                self.assertEqual(result[key], info[key])
                            self.assertEqual(result["length"], length)
                            self.assertEqual(result["outcome"], expected_outcome)
                            outcome = result["outcome"]
                            expected, info = env.reset(seed=int(reseed.integers(2**31)))
                        assert_observation(slot.observation, expected)
                        assert_bytes(slot.mask, info["action_mask"])
                        if outcome is not None:
                            break
                    self.assertEqual(outcome, expected_outcome)
                    parent.send(None)
                    actor.join(10)
                    self.assertEqual(actor.exitcode, 0)
                finally:
                    parent.close()
                    child.close()
                    if actor.is_alive():
                        actor.terminate()
                        actor.join()
                    actor.close()
                    slot.close(unlink=True)
                    env.close()


if __name__ == "__main__":
    unittest.main()
