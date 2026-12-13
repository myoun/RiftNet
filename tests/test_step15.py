"""Step 15: description tag encoder, structured metadata, and episode-level ID dropout."""

from contextlib import nullcontext
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from riftnet import baseline
from riftnet.adapter import EQUIPMENT_OFFSET, SHOP_DONE, SHOP_OFFSET, SPELL_CATALOG_SIZE, SUMMONER_BUILD, UPGRADE_OFFSET, UPGRADES_PER_SPELL, HeadlessSession, shop_items
from riftnet.advisor import AdvisorPolicy, LiveAdvisorState
from riftnet.desc_tags import (
    DESC_EMBED_DIM, MAX_EQUIPMENT, DescCatalog, DescIndex, build_desc_catalog,
    extract_highlight_keywords, extract_structural_tags, save_desc_cache, strip_markup,
)
from riftnet.env import RiftEnv
from riftnet.install import discover
from riftnet.ppo import Config, SpatialPolicy, _Tally, build, id_dropout_probability, load, load_into, train

ENGINE = os.environ.get("RIFTNET_GAME_DIR")
FI_S14_CHECKPOINT = Path(r"D:\RiftNet\artifacts\fi-s14\model-final.pt")


def _synthetic_catalog(num_spells=8, num_upgrades=12, num_equipment=6, dim=24):
    spells = tuple(f"Spell {i}" for i in range(num_spells))
    upgrades = tuple((f"Spell {i % num_spells}", f"Upg {i}") for i in range(num_upgrades))
    equips = tuple(f"Equip {i}" for i in range(num_equipment))
    index = DescIndex(spells, upgrades, equips, spells, equips)
    rng = np.random.default_rng(123)
    table = rng.uniform(0.0, 1.0, size=(index.num_rows, dim)).astype(np.float32)
    table[0] = 0.0
    vocab = tuple(f"col_{i}" for i in range(dim))
    return DescCatalog(
        index=index,
        vocab=vocab,
        table=table,
        spell_id_to_desc=index.spell_id_to_desc(),
        shop_fixed_desc=index.shop_fixed_desc(),
        desc_hash="synthetic-hash-v1",
        coverage={},
    )


class SyntheticTagExtractionTests(unittest.TestCase):
    def test_markup_stripping_and_synonym_merging(self):
        raw = "Deals [10:damage] [Fire] damage. Enemies are [stunned:stun] and [poisoned] for [3:duration] turns."
        self.assertEqual(strip_markup(raw), "Deals 10 Fire damage. Enemies are stunned and poisoned for 3 turns.")
        kw, neg = extract_highlight_keywords(raw)
        self.assertEqual(kw, {"damage", "fire", "stun", "poison", "duration"})
        self.assertEqual(neg, set())

        raw2 = "Target is [frozen:frozen] and [berserked] or [petrified] and [blinded]."
        kw2, _ = extract_highlight_keywords(raw2)
        self.assertEqual(kw2, {"freeze", "berserk", "petrify", "blind"})

    def test_negation_guard_prevents_status_false_positives(self):
        immune_text = "Allies are immune to [poison] and resist [stun] effects."
        kw, neg = extract_highlight_keywords(immune_text)
        self.assertNotIn("poison", kw)
        self.assertNotIn("stun", kw)
        self.assertIn("eff_resist_up", neg)
        struct = extract_structural_tags(strip_markup(immune_text))
        self.assertNotIn("eff_status", struct)
        self.assertIn("eff_resist_up", struct)

        cannot_text = "You cannot be [stunned:stun], and summoned minions no longer [freeze]."
        kw_c, neg_c = extract_highlight_keywords(cannot_text)
        self.assertEqual(kw_c, set())
        self.assertIn("lim_drawback", neg_c)
        struct_c = extract_structural_tags(strip_markup(cannot_text))
        self.assertNotIn("eff_status", struct_c)
        self.assertIn("lim_drawback", struct_c)

    def test_structural_negation_is_sentence_scoped(self):
        mixed = "Allies are immune to poison. Enemies are stunned for 2 turns."
        struct = extract_structural_tags(mixed)
        self.assertIn("eff_resist_up", struct)
        self.assertIn("eff_status", struct)
        self.assertIn("eff_temporary", struct)


class StandaloneModelTests(unittest.TestCase):
    def _base_config(self, **extra):
        return {
            "width": 16, "distance_maps": True, "monster_info": True, "portal_info": True,
            "rift_choice": True, "rift_reroll": True, "build_choice": True, "shop_anytime": True,
            "shrines": True, "craft_choice": True, "full_info": True, "prior_mix": 0.5,
            "shop_gamma": 0.999, **extra,
        }

    def _random_obs(self, model, batch=2, seed=7):
        from riftnet.adapter import action_count
        from riftnet.env import observation_space

        space = observation_space(
            distance_maps=model.distance, monster_info=model.monster_info, portal_info=model.portal_info,
            rift_choice=model.rift_choice, rift_reroll=model.rift_reroll, build_choice=model.build_choice,
            observe_prior_weight=model.observe_prior_weight, full_info=model.full_info,
            shrines=model.shrines, craft_choice=model.craft_choice, desc_tags=model.desc_tags,
        )
        rng = np.random.default_rng(seed)
        obs = {}
        for key in model.obs_keys:
            field = space.spaces[key]
            if field.dtype == np.bool_:
                arr = np.zeros((batch, *field.shape), dtype=np.bool_)
            elif np.issubdtype(field.dtype, np.integer):
                hi = min(10, int(field.high.flat[0]))
                arr = rng.integers(0, hi + 1, size=(batch, *field.shape), dtype=field.dtype)
            else:
                arr = rng.uniform(0.0, 1.0, size=(batch, *field.shape)).astype(field.dtype)
            obs[key] = torch.from_numpy(arr)
        obs["spell_ids"] = torch.tensor([[1, 2, 0] + [0] * 7, [3, 0, 0] + [0] * 7], dtype=torch.long)
        obs["spells"][:, :, 0] = (obs["spell_ids"] != 0).float()
        if model.desc_tags:
            obs["spell_upgrade_desc"].clamp_(max=model.desc_table.shape[0] - 1)
            obs["equipment_desc_ids"].clamp_(max=model.desc_table.shape[0] - 1)
            obs["upgrade_desc_ids"].clamp_(max=model.desc_table.shape[0] - 1)
        n_act = action_count(
            portal_info=model.portal_info, rift_choice=model.rift_choice, rift_reroll=model.rift_reroll,
            build_choice=model.build_choice, shop_anytime=model.shop_anytime,
            shrines=model.shrines, craft_choice=model.craft_choice,
        )
        mask = torch.ones((batch, n_act), dtype=torch.bool)
        return obs, mask

    def test_padding_row_zero_and_cache_sync_and_roundtrip(self):
        cat = _synthetic_catalog()
        cfg = self._base_config(
            desc_tags=True, desc_rows=int(cat.table.shape[0]), desc_dim=int(cat.table.shape[1]),
            desc_hash=cat.desc_hash,
        )
        model = build(cfg)
        model.set_desc_catalog(cat)
        # Train mode: E[0] must be exact zero even though desc_mlp has biases.
        model.train()
        e_train = model._encode_desc_table()
        self.assertTrue(torch.equal(e_train[0], torch.zeros(DESC_EMBED_DIM)))
        self.assertGreater(float(e_train[1:].detach().abs().sum()), 0.0)

        # Eval mode: _desc_cache must match train() encoding and keep E[0] == 0.
        model.eval()
        with torch.no_grad():
            e_eval = model._encode_desc_table()
        self.assertTrue(torch.equal(e_eval[0], torch.zeros(DESC_EMBED_DIM)))
        torch.testing.assert_close(e_eval, e_train.detach())

        # Save/load round-trip in a temporary checkpoint without game installed.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ckpt.pt"
            torch.save({"model": model.state_dict(), "config": cfg}, path)
            reloaded = load(path)
            obs, mask = self._random_obs(model)
            with torch.no_grad():
                out1 = model(obs, include_long=True, mask=mask)
                out2 = reloaded(obs, include_long=True, mask=mask)
            for a, b in zip(out1, out2):
                self.assertEqual(a.numpy().tobytes(), b.numpy().tobytes())

        # Perturbing desc_mlp weights + load_state_dict in eval() refreshes cache in-place.
        cache_ptr = model._desc_cache.data_ptr()
        mutated = {k: v.clone() for k, v in model.state_dict().items()}
        mutated["desc_mlp.0.weight"] = mutated["desc_mlp.0.weight"] + 0.5
        model.load_state_dict(mutated)
        self.assertEqual(model._desc_cache.data_ptr(), cache_ptr)
        with torch.no_grad():
            expected_e = model.desc_mlp(model.desc_table[1:])
        torch.testing.assert_close(model._desc_cache[1:], expected_e)

    def test_zero_init_growth_and_hidden_spell_masking(self):
        cat = _synthetic_catalog()
        old_cfg = self._base_config()
        old = build(old_cfg)
        new_cfg = self._base_config(
            desc_tags=True, desc_rows=int(cat.table.shape[0]), desc_dim=int(cat.table.shape[1]),
            desc_hash=cat.desc_hash,
        )
        new = build(new_cfg)
        new.set_desc_catalog(cat)
        load_into(new, old.state_dict())

        obs, mask = self._random_obs(new)
        old_obs = {k: obs[k] for k in old.obs_keys}
        for mode in (True, False):
            old.train(mode)
            new.train(mode)
            with torch.no_grad():
                o = old(old_obs, include_long=True, mask=mask)
                n = new(obs, include_long=True, mask=mask)
            for a, b in zip(o, n):
                self.assertEqual(a.numpy().tobytes(), b.numpy().tobytes())

        # Verify spell_id_hidden masks spell_embed without changing desc_table lookup.
        with torch.no_grad():
            nn.init.normal_(new.desc_spell_context.weight, std=0.2)
            obs_vis = {k: v.clone() for k, v in obs.items()}
            obs_hid = {k: v.clone() for k, v in obs.items()}
            obs_hid["spell_id_hidden"][:, 0] = True
            _, _, desc_vis, ctx_vis = new._spell_context(obs_vis, new._encode_desc_table())
            _, _, desc_hid, ctx_hid = new._spell_context(obs_hid, new._encode_desc_table())
            # Description vector itself is unchanged even though spell ID embedding was hidden.
            self.assertEqual(desc_vis.numpy().tobytes(), desc_hid.numpy().tobytes())
            # Context vector differs because spell_embed[spell_ids[:, 0]] was masked to 0.
            self.assertFalse(torch.equal(ctx_vis, ctx_hid))

    def test_refresh_desc_on_load_into_and_hash_mismatch_error(self):
        cat1 = _synthetic_catalog(num_spells=8, num_upgrades=12, num_equipment=6, dim=24)
        cat2 = _synthetic_catalog(num_spells=9, num_upgrades=14, num_equipment=6, dim=24)
        cfg1 = self._base_config(desc_tags=True, desc_rows=int(cat1.table.shape[0]), desc_dim=24, desc_hash="hash-1")
        m1 = build(cfg1)
        m1.set_desc_catalog(cat1)
        cfg2 = self._base_config(desc_tags=True, desc_rows=int(cat2.table.shape[0]), desc_dim=24, desc_hash="hash-2")
        m2 = build(cfg2)
        m2.set_desc_catalog(cat2)
        with self.assertRaisesRegex(ValueError, "Cannot start from this checkpoint"):
            load_into(m2, m1.state_dict(), refresh_desc=False)
        load_into(m2, m1.state_dict(), refresh_desc=True)
        torch.testing.assert_close(m2.desc_table, torch.as_tensor(cat2.table))

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            init_path = Path(directory) / "init.pt"
            torch.save({"model": m1.state_dict(), "config": cfg1}, init_path)
            with patch("riftnet.adapter.HeadlessSession") as mock_session, \
                    patch("riftnet.install.discover"), \
                    patch("riftnet.desc_tags.build_desc_catalog", return_value=cat2):
                mock_session.return_value.__enter__.return_value.game = SimpleNamespace()
                mock_session.return_value.__enter__.return_value.engine = SimpleNamespace(Level=SimpleNamespace())
                with self.assertRaisesRegex(ValueError, "refresh-desc-table"):
                    train(None, Config(desc_tags=True, init=str(init_path)), out)

    def test_resume_dropout_ramp_and_tally_hidden_metrics(self):
        self.assertEqual(id_dropout_probability(0.15, 1_000_000, 0), 0.0)
        self.assertAlmostEqual(id_dropout_probability(0.15, 1_000_000, 500_000), 0.075)
        self.assertAlmostEqual(id_dropout_probability(0.15, 1_000_000, 1_500_000), 0.15)
        self.assertEqual(id_dropout_probability(0.15, 0, 0), 0.15)

        tally = _Tally()
        tally.add({
            "done": True, "outcome": "death", "realm": 4, "level_cleared": True, "length": 50,
            "start_spell": "Wolf", "had_forced_buys": False, "cast": False, "cast_on_enemy": False,
            "hidden_metrics": [1, 3, 10, 4, 20, 10],
        })
        summary = tally.summary()
        self.assertAlmostEqual(summary["hidden_buy_share"], 0.25)
        self.assertAlmostEqual(summary["hidden_cast_rate"], 0.4)
        self.assertAlmostEqual(summary["visible_cast_rate"], 0.5)


@unittest.skipUnless(ENGINE, "set RIFTNET_GAME_DIR for engine integration tests")
class LiveEngineStep15Tests(unittest.TestCase):
    def test_live_catalog_determinism_coverage_and_no_raw_text_in_cache(self):
        with HeadlessSession(discover(None)) as session:
            session.reset(0)
            cat1 = build_desc_catalog(session.game, session.engine.Level)
            cat2 = build_desc_catalog(session.game, session.engine.Level)
            self.assertEqual(cat1.desc_hash, cat2.desc_hash)
            np.testing.assert_array_equal(cat1.table, cat2.table)
            self.assertTrue(np.all(cat1.table[0] == 0.0))
            self.assertGreaterEqual(cat1.coverage["spell"]["rate"], 0.95)
            self.assertGreaterEqual(cat1.coverage["upgrade"]["rate"], 0.90)
            self.assertGreaterEqual(cat1.coverage["equipment"]["rate"], 0.90)

            # Empty-description upgrades (35) and equipment (60) must be covered by structured metadata.
            for sp in session.game.all_player_spells:
                for u in sp.spell_upgrades:
                    if not u.get_description():
                        row = cat1.index.upgrade_row(sp.name, u.name)
                        self.assertGreater(float(np.abs(cat1.table[row]).sum()), 1.0)
            for eq in session.game.all_player_items:
                if not eq.get_description():
                    row = cat1.index.equipment_row(eq.name)
                    self.assertGreater(float(np.abs(cat1.table[row]).sum()), 1.0)

            with tempfile.TemporaryDirectory() as directory:
                meta_path, table_path = save_desc_cache(cat1, Path(directory))
                meta_text = meta_path.read_text(encoding="utf-8")
                meta = json.loads(meta_text)
                self.assertEqual(meta["desc_hash"], cat1.desc_hash)
                self.assertNotIn("description", meta_text.lower())
                with np.load(table_path) as loaded_npz:
                    np.testing.assert_array_equal(loaded_npz["table"], cat1.table)

    def test_shop_mappings_and_id_dropout_zero_leakage(self):
        env = RiftEnv(
            max_steps=200, until_realm=None, distance_maps=True, monster_info=True, portal_info=True,
            auto_preview=True, rift_choice=True, rift_reroll=True, build_choice=True,
            build=SUMMONER_BUILD, shop_anytime=True, shrines=True, craft_choice=True,
            full_info=True, desc_tags=True, id_dropout=0.5,
        )
        self.addCleanup(env.close)
        obs1, _ = env.reset(seed=21)
        hidden_1 = (set(env._hidden_spells), set(env._hidden_upgrades), set(env._hidden_equipment))
        self.assertTrue(all(hidden_1))
        obs2, _ = env.reset(seed=21)
        hidden_2 = (set(env._hidden_spells), set(env._hidden_upgrades), set(env._hidden_equipment))
        self.assertEqual(hidden_1, hidden_2)
        for key in obs1:
            if key != "rift_previews":
                np.testing.assert_array_equal(obs1[key], obs2[key])

        # Verify upgrade_desc_ids matches spell.spell_upgrades and equipment_desc_ids matches player.equipment.
        game = env.session.game
        with env.session.scope():
            from Spells import FireballSpell
            # Ensure owned spell, owned upgrade, owned equipment, and craft selection exist.
            if not game.p1.spells:
                game.try_shop(FireballSpell())
            sp = game.p1.spells[0]
            upg = sp.spell_upgrades[0]
            game.buy_upgrade(upg, free=True)
            eq_item = next(it for it in game.all_player_items if it.name in env._hidden_equipment)
            vis_eq = next(it for it in game.all_player_items if it.name not in env._hidden_equipment)
            game.p1.equip(eq_item.clone())
            game.p1.equip(vis_eq.clone())
            env._hidden_upgrades = frozenset({(sp.name, upg.name)})
            env._hidden_spells = frozenset({sp.name})
            # Set active craft selection on hidden equipment to check craft_ids[0] == 0.
            game._riftnet_craft = SimpleNamespace(
                item=eq_item, picked=[], remaining=(), components=[], legal_slots=lambda: []
            )
            env._shop_signature = None
            env._refresh_shop()
            obs = env._observation()
            del game._riftnet_craft

        self.assertTrue(env.observation_space.contains(obs))
        self.assertTrue(obs["spell_id_hidden"][0])
        self.assertEqual(obs["spell_upgrade_desc"][0, 0], env._desc_index.upgrade_row(sp.name, upg.name))
        self.assertEqual(obs["spell_upgrades"][0, 0], 0)
        self.assertEqual(obs["craft_ids"][0], 0)
        self.assertEqual(obs["equipment_desc_ids"][0], env._desc_index.equipment_row(eq_item.name))
        self.assertEqual(obs["equipment_desc_ids"][1], env._desc_index.equipment_row(vis_eq.name))
        # Verify shop upgrade slots match spell.spell_upgrades[j].
        for j, u in enumerate(sp.spell_upgrades):
            self.assertEqual(obs["upgrade_desc_ids"][j], env._desc_index.upgrade_row(sp.name, u.name))
        # Hidden equipment/upgrade must not appear by hash ID in inventory_ids.
        from riftnet.full_info import object_id
        self.assertNotIn(object_id(eq_item), obs["inventory_ids"])
        self.assertNotIn(object_id(upg), obs["inventory_ids"])
        self.assertIn(object_id(vis_eq), obs["inventory_ids"])

    def test_advisor_with_desc_tags(self):
        with HeadlessSession(discover(None)) as session:
            session.reset(0)
            cat = build_desc_catalog(session.game, session.engine.Level)
            cfg = {
                "width": 16, "distance_maps": True, "monster_info": True, "portal_info": True,
                "auto_preview": True, "rift_choice": True, "rift_reroll": True, "build_choice": True,
                "shop_anytime": True, "shrines": True, "craft_choice": True, "full_info": True,
                "prior_build": "summoner", "prior_mix": 0.5, "shop_gamma": 0.999,
                "desc_tags": True, "desc_rows": int(cat.table.shape[0]),
                "desc_dim": int(cat.table.shape[1]), "desc_hash": cat.desc_hash,
            }
            model = build(cfg).eval()
            model.set_desc_catalog(cat)
            state = LiveAdvisorState(session.game, session.engine, model)
            obs, mask = state.snapshot()
            policy = AdvisorPolicy(model)
            advice = policy.advise(obs, mask, lambda a: a.kind)
            self.assertIsNotNone(advice)
            self.assertGreater(len(advice.ranked), 0)

    def test_baseline_hide_ids_enables_100_percent_dropout(self):
        with tempfile.TemporaryDirectory() as directory, HeadlessSession(discover(None)) as session:
            session.reset(0)
            cat = build_desc_catalog(session.game, session.engine.Level)
            cfg = {
                "width": 16, "distance_maps": True, "monster_info": True, "portal_info": True,
                "auto_preview": True, "rift_choice": True, "rift_reroll": True, "build_choice": True,
                "shop_anytime": True, "shrines": True, "craft_choice": True, "full_info": True,
                "prior_build": "summoner", "prior_mix": 0.5, "shop_gamma": 0.999,
                "desc_tags": True, "desc_rows": int(cat.table.shape[0]),
                "desc_dim": int(cat.table.shape[1]), "desc_hash": cat.desc_hash,
            }
            model = build(cfg).eval()
            model.set_desc_catalog(cat)
            ckpt = Path(directory) / "m.pt"
            torch.save({"model": model.state_dict(), "config": cfg}, ckpt)
            report = baseline.evaluate(discover(None), ("ppo",), 100000, 1, 5, 1, checkpoint=ckpt, hide_ids=True)
            self.assertTrue(report.get("hide_ids"))

    @unittest.skipUnless(FI_S14_CHECKPOINT.is_file(), "requires fi-s14 checkpoint")
    def test_bit_exact_equivalence_vs_fi_s14_including_preview_scores(self):
        ckpt = torch.load(FI_S14_CHECKPOINT, map_location="cpu", weights_only=True)
        old_model = load(FI_S14_CHECKPOINT, device="cpu")
        common = dict(
            max_steps=200, until_realm=None, distance_maps=True, monster_info=True, portal_info=True,
            auto_preview=True, rift_choice=True, rift_reroll=True, build_choice=True,
            build=SUMMONER_BUILD, prior_mix=0.5, shop_anytime=True, shrines=True, craft_choice=True,
            full_info=True,
        )
        env_old = RiftEnv(**common, desc_tags=False)
        env_new = RiftEnv(**common, desc_tags=True, id_dropout=0.0)
        self.addCleanup(env_old.close)
        self.addCleanup(env_new.close)
        obs_old, info_old = env_old.reset(seed=17)
        obs_new, info_new = env_new.reset(seed=17)
        # Clear realm 1 in both envs so open rift previews exist for preview_scores().
        for env in (env_old, env_new):
            with env.session.scope():
                game = env.session.game
                for unit in list(game.cur_level.units):
                    if unit.team != game.p1.team:
                        unit.kill(trigger_death_event=False)
        from riftnet.adapter import PASS_SLOT
        obs_old, _, _, _, info_old = env_old.step(PASS_SLOT)
        obs_new, _, _, _, info_new = env_new.step(PASS_SLOT)
        self.assertGreater(len(obs_new.get("rift_previews", ())), 0)

        cat = build_desc_catalog(env_new.session.game, env_new.session.engine.Level)
        new_cfg = {
            **ckpt["config"], "desc_tags": True, "desc_rows": int(cat.table.shape[0]),
            "desc_dim": int(cat.table.shape[1]), "desc_hash": cat.desc_hash,
        }
        new_model = build(new_cfg)
        new_model.set_desc_catalog(cat)
        load_into(new_model, ckpt["model"])

        for mode in (True, False):
            old_model.train(mode)
            new_model.train(mode)
            t_old = {k: torch.as_tensor(obs_old[k][None]) for k in old_model.obs_keys}
            t_new = {k: torch.as_tensor(obs_new[k][None]) for k in new_model.obs_keys}
            mask = torch.as_tensor(info_old["action_mask"][None])
            previews = [(0, p) for p in obs_new.get("rift_previews", ())]
            with torch.no_grad():
                p_old = old_model.preview_scores(t_old, [(0, p) for p in obs_old.get("rift_previews", ())])
                p_new = new_model.preview_scores(t_new, previews)
                self.assertEqual(p_old.numpy().tobytes(), p_new.numpy().tobytes())
                o = old_model(t_old, include_long=True, preview_delta=p_old, mask=mask)
                n = new_model(t_new, include_long=True, preview_delta=p_new, mask=mask)
            for a, b in zip(o, n):
                self.assertEqual(a.numpy().tobytes(), b.numpy().tobytes())


if __name__ == "__main__":
    unittest.main()
