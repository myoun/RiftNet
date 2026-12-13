import copy
import importlib.util
import unittest

import numpy as np

HAS_TORCH = bool(importlib.util.find_spec("torch"))
if HAS_TORCH:
    import torch
    from torch import nn
    from torch.nn import functional as F

    from riftnet import ppo
    from riftnet.adapter import action_count
    from riftnet.env import observation_space

CUDA = HAS_TORCH and torch.cuda.is_available()


@unittest.skipUnless(CUDA, "needs CUDA")
class SparseIdEmbeddingTests(unittest.TestCase):
    def _case(self, count, dtype, density, seed=0):
        gen = torch.Generator().manual_seed(seed)
        ids = torch.randint(1, 40, (count,), generator=gen)
        ids = ids * (torch.rand(count, generator=gen) < density)
        return ids.to(dtype).reshape(-1, 4).cuda()

    def test_forward_and_gradient_match_dense(self):
        torch.manual_seed(0)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        sparse = ppo._SparseIdEmbedding(2048, 5, padding_idx=0).cuda()
        dense = nn.Embedding(2048, 5, padding_idx=0).cuda()
        dense.load_state_dict(sparse.state_dict())
        self.assertEqual(list(sparse.state_dict()), ["weight"])
        for count, density in ((16000, 0.5), (400, 0.5), (3200, 0.1), (3200, 0.5), (8000, 0.0), (6000, 1.0), (12000, 0.01)):
            for dtype in (torch.int32, torch.int64):
                ids = self._case(count, dtype, density)
                up = torch.randn(*ids.shape, 5, device="cuda")
                outs = []
                for module in (dense, sparse):
                    module.weight.grad = None
                    out = module(ids)
                    (out * up).sum().backward()
                    outs.append(out)
                with self.subTest(count=count, dtype=dtype, density=density):
                    self.assertTrue(torch.equal(outs[0], outs[1]))
                    self.assertTrue(torch.equal(dense.weight.grad, sparse.weight.grad))

    def test_nonzero_padding_row_forward_matches(self):
        sparse = ppo._SparseIdEmbedding(2048, 3, padding_idx=0).cuda()
        with torch.no_grad():
            sparse.weight[0] = 1.5
        ids = (torch.randint(0, 9, (4000,), device="cuda") * (torch.rand(4000, device="cuda") < 0.1)).reshape(-1, 4)
        self.assertTrue(torch.equal(sparse(ids), F.embedding(ids, sparse.weight, padding_idx=0)))

    def test_no_grad_uses_dense_path(self):
        sparse = ppo._SparseIdEmbedding(2048, 5, padding_idx=0).cuda()
        ids = self._case(4000, torch.int64, 0.3)
        with torch.no_grad():
            out = sparse(ids)
        self.assertTrue(torch.equal(out, F.embedding(ids, sparse.weight, padding_idx=0)))


@unittest.skipUnless(HAS_TORCH, "needs torch")
class SparseIdEmbeddingCpuTests(unittest.TestCase):
    def test_cpu_inputs_stay_dense(self):
        module = ppo._SparseIdEmbedding(2048, 3, padding_idx=0)
        ids = torch.tensor([[0, 3], [2, 0]])
        self.assertTrue(torch.equal(module(ids), F.embedding(ids, module.weight, padding_idx=0)))


@unittest.skipUnless(CUDA, "needs CUDA")
class FullModelGradientTests(unittest.TestCase):
    CONFIG = dict(width=32, full_info=True, monster_info=True, portal_info=True, shrines=True, craft_choice=True,
                  rift_choice=True, build_choice=True, shop_anytime=True, shop_gamma=0.999, prior_mix=0.5)

    def _batch(self, model, rows, density=0.02):
        space = observation_space(distance_maps=False, rift_reroll=False, monster_info=True, portal_info=True,
                                  rift_choice=True, build_choice=True, shrines=True, craft_choice=True,
                                  observe_prior_weight=model.observe_prior_weight, full_info=True)
        rng = np.random.default_rng(0)
        obs = {}
        for key in model.obs_keys:
            field = space.spaces[key]
            keep = rng.random((rows, *field.shape)) < density
            if np.issubdtype(field.dtype, np.integer):
                values = rng.integers(1, int(field.high.max()) + 1, (rows, *field.shape))
            else:
                values = rng.random((rows, *field.shape)) if key in ("board", "player", "spells") else rng.normal(size=(rows, *field.shape))
                if key in ("board", "player", "spells", "shop_state", "rift_choice", "craft_prior", "craft_components", "craft_target", "spell_detail", "shop_items", "portals", "tactical"):
                    values = np.abs(values).clip(0, 1)
            obs[key] = torch.as_tensor((values * keep).astype(field.dtype)).cuda()
        obs["spell_ids"] = torch.as_tensor(rng.integers(0, 255, (rows, *space.spaces["spell_ids"].shape))).cuda()
        return obs

    def _grads(self, model, obs, mask, weights):
        model.zero_grad(set_to_none=True)
        dist, value, long = model.distribution(obs, mask, include_long=True)
        loss = (dist.logits.clamp_min(-1e3) * weights).sum() + value.sum() + long.sum()
        loss.backward()
        return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    def test_all_parameter_gradients_identical(self):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(0)
        model = ppo.build(self.CONFIG).cuda().train()
        for projection in (model.details_board, model.details_global, model.details_spell_query,
                           model.details_spell_context, model.details_tactical, model.shrine_board):
            nn.init.normal_(projection.weight, std=0.05)  # zero-initialised weights would hide embedding gradients
        stock = copy.deepcopy(model)
        for module in stock.modules():
            if isinstance(module, ppo._SparseIdEmbedding):
                module.forward = lambda ids, module=module: nn.Embedding.forward(module, ids)
        rows = 1024
        obs = self._batch(model, rows)
        actions = action_count(portal_info=True, rift_choice=True, rift_reroll=False, build_choice=True,
                               shop_anytime=True, shrines=True, craft_choice=True)
        mask = torch.ones(rows, int(actions), dtype=torch.bool, device="cuda")
        weights = torch.randn(rows, int(actions), device="cuda")
        new, old = self._grads(model, obs, mask, weights), self._grads(stock, obs, mask, weights)
        self.assertEqual(new.keys(), old.keys())
        for name in ("monster_embed.weight", "shrine_embed.weight", "craft_embed.weight", "details_embedding.weight"):
            self.assertGreater(float(old[name].abs().sum()), 0, name)
        self.assertEqual([name for name in old if not torch.equal(old[name], new[name])], [])


@unittest.skipUnless(CUDA, "needs CUDA")
class SamplerLaneTests(unittest.TestCase):
    CAPACITY = 16

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = ppo.build(FullModelGradientTests.CONFIG).cuda().eval()
        nn.init.normal_(cls.model.rift_preview.weight, std=0.5)  # zero-initialised weights would hide previews
        cls.actions = int(action_count(portal_info=True, rift_choice=True, rift_reroll=False, build_choice=True,
                                       shop_anytime=True, shrines=True, craft_choice=True))
        batch = FullModelGradientTests._batch(None, cls.model, 2 * cls.CAPACITY, density=0.05)
        cls.obs = {key: value.cpu() for key, value in batch.items()}
        cls.rows = [{key: value[i].numpy() for key, value in cls.obs.items()} for i in range(2 * cls.CAPACITY)]
        rng = np.random.default_rng(1)
        cls.masks = rng.random((2 * cls.CAPACITY, cls.actions)) > 0.9
        cls.masks[:, 0] = True
        cls.sampler = ppo._Sampler(cls.model, cls.CAPACITY, torch.device("cuda"), cls.rows[0], cls.actions)

    def _eager(self, start, m, previews=()):
        eager = {key: value[start:start + m].cuda() for key, value in self.obs.items()}
        mask = torch.as_tensor(self.masks[start:start + m]).cuda()
        with torch.no_grad():
            return self.model.distribution(eager, mask, include_long=True, previews=previews), eager

    def test_lanes_are_powers_of_two_below_capacity(self):
        self.assertEqual([lane.capacity for lane in self.sampler.lanes], [1, 2, 4, 8, 16])
        self.assertEqual([lane.capacity for lane in ppo._Sampler(
            self.model, 12, torch.device("cuda"), self.rows[0], self.actions).lanes], [1, 2, 4, 8, 12])
        self.assertEqual(len(ppo._Sampler(self.model, 1, torch.device("cuda"), self.rows[0], self.actions).lanes), 1)

    def test_every_row_count_matches_eager_model(self):
        for m in range(1, self.CAPACITY + 1):
            with self.subTest(m=m):
                actions, logps, values, long_values = self.sampler(self.rows[:m], list(self.masks[:m]))
                self.assertEqual((len(actions), len(logps), len(values), len(long_values)), (m,) * 4)
                self.assertTrue(self.masks[np.arange(m), actions].all())
                (dist, value, long), _ = self._eager(0, m)
                expected = dist.log_prob(torch.as_tensor(actions).cuda())
                np.testing.assert_allclose(logps, expected.cpu().numpy(), atol=1e-4, rtol=1e-4)
                np.testing.assert_allclose(values, value.cpu().numpy(), atol=1e-4, rtol=1e-4)
                np.testing.assert_allclose(long_values, long.cpu().numpy(), atol=1e-4, rtol=1e-4)

    def test_tails_and_previews_through_every_lane(self):
        for m in (1, 2, 3, 5, 8, 9, 16):
            for tail_count in sorted({0, 1, m}):
                with self.subTest(m=m, tails=tail_count):
                    tails = self.rows[m:m + tail_count]
                    previews = [(row, {"tile": 3 * row + 1, **self.rows[m + row]}) for row in range(0, m, 2)]
                    actions, logps, values, long_values, tail_values, tail_long = self.sampler(
                        self.rows[:m], list(self.masks[:m]), tails, previews=previews)
                    self.assertEqual((len(tail_values), len(tail_long)), (tail_count, tail_count))
                    (dist, value, long), _ = self._eager(0, m, previews)
                    expected = dist.log_prob(torch.as_tensor(actions).cuda())
                    np.testing.assert_allclose(logps, expected.cpu().numpy(), atol=1e-4, rtol=1e-4)
                    np.testing.assert_allclose(values, value.cpu().numpy(), atol=1e-4, rtol=1e-4)
                    if tail_count:
                        (_, tail_value, tail_longs), _ = self._eager(m, tail_count)
                        np.testing.assert_allclose(tail_values, tail_value.cpu().numpy(), atol=1e-4, rtol=1e-4)
                        np.testing.assert_allclose(tail_long, tail_longs.cpu().numpy(), atol=1e-4, rtol=1e-4)
        # A lane that skipped previews must not keep a stale delta.
        plain = self.sampler(self.rows[:2], list(self.masks[:2]))
        (dist, value, _), _ = self._eager(0, 2)
        np.testing.assert_allclose(plain[2], value.cpu().numpy(), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(plain[1], dist.log_prob(torch.as_tensor(plain[0]).cuda()).cpu().numpy(),
                                   atol=1e-4, rtol=1e-4)

    def test_single_row_lane_samples_the_softmax(self):
        mask = np.zeros(self.actions, dtype=bool)
        mask[[0, 5, 9, 20]] = True
        with torch.no_grad():
            logits = self.model({key: value[:1].cuda() for key, value in self.obs.items()})[0].cpu()[0]
        probabilities = torch.softmax(logits.masked_fill(~torch.as_tensor(mask), -1e30), 0).numpy()
        counts = np.zeros(self.actions)
        for _ in range(4000):
            counts[self.sampler([self.rows[0]], [mask])[0][0]] += 1
        self.assertEqual(counts[~mask].sum(), 0)
        self.assertLess(np.abs(counts / 4000 - probabilities).max(), 0.03)


if __name__ == "__main__":
    unittest.main()
