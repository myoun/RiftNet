"""Exercise Seed Mode against the installed engine without writing to the installation."""
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from riftnet import baseline, exam, exam_bank
from riftnet.adapter import PASS_SLOT, Action, HeadlessSession, _load_engine, decode
from riftnet.env import RiftEnv
from riftnet.install import discover
from riftnet.policies import explorer
from riftnet.seed_mode import load_seed_mode
from riftnet.snapshots import restore_entry, snapshot_entry

ROOT = Path(__file__).resolve().parents[1]
CODE = "3754U3PX5U"


def unit_report(unit):
    return [unit.name, unit.x, unit.y, unit.cur_hp, unit.max_hp, unit.team,
            [tag.name for tag in unit.tags], [(spell.name, getattr(spell, "damage", None),
                getattr(spell, "duration", None), spell.cur_charges) for spell in unit.spells],
            [(buff.name, buff.turns_left) for buff in unit.buffs]]


def reward_report(shrine):
    if shrine is None:
        return None
    if hasattr(shrine, "component"):
        return shrine.component.name
    if hasattr(shrine, "params") and hasattr(shrine.params, "vault"):
        return ["Vault", shrine.params.vault.id]
    return [shrine.name, [item.name for item in getattr(shrine, "items", ())]]


def world_report(level):
    return [
        tuple(level.start_pos),
        [(t.x, t.y, t.can_walk, t.can_see, t.tileset, t.chasm_type) for t in level.iter_tiles()],
        [unit_report(u) for u in level.units],
        [(type(p).__name__, p.x, p.y, reward_report(p)) for p in level.props
         if not hasattr(p, "level_gen_params")],
    ]


def offers(game, engine, preview_all=True):
    result = {}
    for portal in list(game.cur_level.props):
        if not isinstance(portal, engine.Level.Portal):
            continue
        portal.unlock()
        params = portal.level_gen_params
        if getattr(params, "is_vault", False):
            # The vault reward is a separate route alongside the standard rifts.
            continue
        portal.get_extra_examine_tooltips()
        key = params._seed_mode_key
        level = params.make_level() if preview_all else None
        result[key] = (portal, [params.level_id, params.biome.tileset,
                               [u.name for u in params.bosses],
                               [component.name for component in params.components],
                               reward_report(params.shrine),
                               world_report(level) if level is not None else None])
    return result


def clear_and_enter(game, portal=None):
    # Skip the fight in this world test so it covers all realm difficulties.
    for unit in list(game.cur_level.units):
        if unit is not game.p1:
            unit.kill(trigger_death_event=False)
    game.check_triggers()
    if portal is None:
        return
    game.cur_level.cur_portal = portal
    game.enter_portal()
    level = game.next_level
    positions = [level.start_pos, *level.iter_tiles()]
    destination = next(point for point in positions if level.can_stand(point.x, point.y, game.p1))
    assert game.try_deploy(destination.x, destination.y)


def trace(setup_realms):
    report = []
    with HeadlessSession(discover()) as session:
        session.reset(1, seed_mode=CODE)
        game = session.game
        chooser = random.Random(428)
        # Noise recreates other menus and processes consuming different ambient draws.
        noise = random.Random(int(os.getenv("PYTHONHASHSEED", "1")))
        for _ in range(setup_realms):
            with session.scope():
                choices = offers(game, session.engine, preview_all=False)
                portal = choices[sorted(choices)[0]][0]
                report.append(world_report(game.cur_level))
                clear_and_enter(game, portal)
                session._settle()
        for _ in range(150):
            if game.gameover or game.victory:
                break
            slots = session.slots()
            candidates = [decode(slot) for slot in slots]
            casts = [action for action in candidates if action.kind == "cast"]
            actions = casts or [action for action in candidates if action.kind in {"move", "pass"}]
            action = chooser.choice(actions) if setup_realms and actions else Action("pass")
            for _ in range(noise.randrange(20)):
                random.random()
            session.step(action)
            with session.scope():
                report.append([action, game.level_num, game.total_turns, game.cur_level.turn_no,
                               [unit_report(u) for u in game.cur_level.units],
                               tuple(game.cur_level.combat_log.get(game.cur_level.turn_no, ()))])
        assert game.gameover or game.victory, "Replay must reach a terminal screen"
        return report


class SeedModeTest(unittest.TestCase):
    def test_world_independent_of_play_and_routes(self):
        with HeadlessSession(discover()) as left, HeadlessSession(discover()) as right:
            left.reset(1, start_spell="Magic Missile", seed_mode=CODE)
            right.reset(9, start_spell="Fireball", seed_mode=CODE)
            self.assertEqual(world_report(left.game.cur_level)[:2], world_report(right.game.cur_level)[:2])
            middle = 0
            while left.game.level_num < 21:
                expected = left.game.level_num
                with left.scope():
                    clear_and_enter(left.game)
                    a = offers(left.game, left.engine)
                with right.scope():
                    right.game.p1.xp += 20
                    # Stay below the vanilla spell limit: once it is reached, spell-slot-gated
                    # rewards (scrolls, Shrine of Knowledge) become ineligible by design.
                    item = next((s for s in right.game.all_player_spells
                                 if right.game.can_shop(s)), None)
                    if item is not None and len(right.game.p1.spells) < 6:
                        self.assertTrue(right.game.try_shop(item))
                    clear_and_enter(right.game)
                    b = offers(right.game, right.engine)
                self.assertEqual(a.keys(), b.keys(), f"realm {expected}")
                self.assertEqual({key: state for key, (_, state) in a.items()},
                                 {key: state for key, (_, state) in b.items()}, f"realm {expected}")
                with left.scope():
                    clear_and_enter(left.game, a[min(a)][0])
                    left._settle()
                with right.scope():
                    chosen = b[max(b)][0]
                    if expected in (3, 6, 9, 12, 15, 19):
                        right.game.rift_rerolls = 1
                        right.game.try_reroll_rifts()
                        rerolled = offers(right.game, right.engine)
                        chosen = rerolled[min(rerolled)][0]
                    clear_and_enter(right.game, chosen)
                    right._settle()
                if expected < 5:
                    for _ in range(1 + middle % 2):
                        right.step(Action("pass"))
                middle += 1
            with left.scope():
                left.game.p1.cur_hp = 0
                left.game.check_triggers()
            with right.scope():
                right.game.p1.cur_hp = 0
                right.game.check_triggers()
            self.assertTrue(left.game.gameover and right.game.gameover)
            self.assertNotEqual(left.game.total_turns, right.game.total_turns)

    def test_rerolls_ignore_earlier_generators_and_combat(self):
        with HeadlessSession(discover()) as left, HeadlessSession(discover()) as right:
            left.reset(1, seed_mode=CODE)
            right.reset(2, start_spell="Fireball", seed_mode=CODE)
            for _ in range(5):
                right.step(Action("pass"))
            with right.scope():
                offers(right.game, right.engine)
                for _ in range(20):
                    right.game.cur_level.gen_params.make_child_generator().make_level()
                removed = next(p for p in right.game.cur_level.props if isinstance(p, right.engine.Level.Portal))
                right.game.cur_level.remove_prop(removed)
            for index in range(1, 4):
                results = []
                for session in (left, right):
                    with session.scope():
                        before = sum(isinstance(p, session.engine.Level.Portal) for p in session.game.cur_level.props)
                        session.game.rift_rerolls = 1
                        self.assertIsNone(session.game.try_reroll_rifts())
                        offered = offers(session.game, session.engine)
                        # Vanilla rule: as many rifts return as were removed (at least one).
                        self.assertEqual(len(offered), max(before, 1))
                        self.assertTrue(all(key[2] == index for key in offered))
                        results.append({key: contents for key, (_, contents) in offered.items()})
                    if session is right:
                        right.step(Action("pass"))
                # Offers are keyed by slot, so a smaller batch is a prefix of a larger one.
                shared = results[0].keys() & results[1].keys()
                self.assertTrue(shared)
                for key in shared:
                    self.assertEqual(results[0][key], results[1][key])

    def test_full_input_trace_matches_across_processes(self):
        results = []
        for hash_seed in ("1", "739"):
            env = {**os.environ, "PYTHONHASHSEED": hash_seed}
            results.append(subprocess.check_output(
                [sys.executable, str(Path(__file__).resolve()), "--trace"], cwd=ROOT, env=env
            ))
        self.assertEqual(*results)

    def test_save_and_continue_preserve_seed_streams_and_settings(self):
        with HeadlessSession(discover()) as session:
            session.reset(1, seed_mode=CODE)
            for _ in range(4):
                session.step(Action("pass"))
            with session.scope():
                import Game

                game = session.game
                mode = load_seed_mode()
                state = mode.seed_state(game)
                state.show_seed = True
                state.achievements = True
                game.rift_rerolls = 1
                game.try_reroll_rifts()
                rng = state.combat.getstate(), game.cur_level.random.getstate()
                filename = os.path.join("saves", "10", "game.dat")
                game.save_game(filename)
                reloaded = Game.continue_game(filename)
                continued = mode.seed_state(reloaded)
                self.assertEqual(continued.code, CODE)
                self.assertEqual(continued.rerolls, {1: 1})
                self.assertTrue(continued.achievements and continued.show_seed)
                self.assertEqual((continued.combat.getstate(), reloaded.cur_level.random.getstate()), rng)
                self.assertEqual([hash(unit) for unit in game.cur_level.units],
                                 [hash(unit) for unit in reloaded.cur_level.units])

    def test_vault_previews_and_spell_tooltips_do_not_consume_combat_rng(self):
        with HeadlessSession(discover()) as session:
            session.reset(1, seed_mode=CODE)
            with session.scope():
                import Spells
                import Vaults

                game = session.game
                state = game._seed_mode
                random_state = state.combat.getstate(), game.cur_level.random.getstate()
                first = Vaults.make_vault_params(game, 4)
                second = Vaults.make_vault_params(game, 4, vault=first.vault.id)
                first.make_level()
                second.make_level()
                self.assertEqual(world_report(first.level), world_report(second.level))
                for factory, choose in (
                    (Spells.SummonKnights, "get_deterministic_random_knight_constructor"),
                    (Spells.BouncingSlimeball, "get_deterministic_slime_constructor"),
                ):
                    spell = factory()
                    spell.caster = game.p1
                    constructor = getattr(spell, choose)
                    self.assertIs(constructor(), constructor())
                self.assertEqual((state.combat.getstate(), game.cur_level.random.getstate()), random_state)

    def test_reroll_batch_matches_between_normal_and_vault_routes(self):
        with HeadlessSession(discover()) as normal, HeadlessSession(discover()) as vault:
            normal.reset(1, seed_mode=CODE)
            vault.reset(2, seed_mode=CODE)
            with normal.scope():
                choices = offers(normal.game, normal.engine, preview_all=False)
                clear_and_enter(normal.game, choices[min(choices)][0])
            with vault.scope():
                import Vaults

                game = vault.game
                level = Vaults.make_vault_params(game, 1).make_level()
                game.next_level, game.deploying = level, True
                pos = next(t for t in level.iter_tiles() if level.can_stand(t.x, t.y, game.p1))
                self.assertTrue(game.try_deploy(pos.x, pos.y))
            results = []
            for session in (normal, vault):
                with session.scope():
                    before = sum(isinstance(p, session.engine.Level.Portal) for p in session.game.cur_level.props)
                    session.game.rift_rerolls = 1
                    session.game.try_reroll_rifts()
                    batch = offers(session.game, session.engine)
                    self.assertGreaterEqual(len(batch), 1)
                    self.assertLessEqual(len(batch), max(before, 1) + 1)  # a vault level may add its own exit
                    results.append({key: details for key, (_, details) in batch.items()})
            shared = results[0].keys() & results[1].keys()
            self.assertTrue(shared)
            for key in shared:
                self.assertEqual(results[0][key], results[1][key])

    def test_vanilla_reward_rules_are_kept(self):
        # Scrolls never offer owned spells, and the vanilla reward kinds (including the
        # Shrine of Offering and slot-gated rewards) keep appearing across realms.
        kinds = set()
        with HeadlessSession(discover()) as session:
            session.reset(1, start_spell="Magic Missile", seed_mode=CODE)
            while session.game.level_num < 21:
                with session.scope():
                    clear_and_enter(session.game)
                    owned = {s.name for s in session.game.p1.spells}
                    for _, (_, info) in offers(session.game, session.engine, preview_all=False).items():
                        shrine = info[4]
                        if isinstance(shrine, list) and shrine and isinstance(shrine[0], str):
                            kinds.add(shrine[0])
                            if shrine[0].startswith("Scroll") or "Scroll" in shrine[0]:
                                self.assertFalse(owned & set(shrine[1]), shrine)
                    nxt = next(iter(offers(session.game, session.engine, preview_all=False).values()))[0]
                    clear_and_enter(session.game, nxt)
                    session._settle()
        self.assertTrue(kinds)

    def test_canonicalization_achievements_and_native_selection(self):
        with HeadlessSession(discover()) as session:
            session.reset(1, seed_mode=CODE)
            with session.scope():
                import Game
                import SteamAdapter

                mode = load_seed_mode()
                self.assertEqual(mode.canonical_seed("연습용 시드"), CODE)
                self.assertEqual(mode.canonical_seed(f"  {CODE.lower()} "), CODE)
                self.assertTrue(all(char in mode.ALPHABET for char in mode.canonical_seed("")))
                records = []
                name = "record_purchase"
                original = getattr(SteamAdapter, name)
                setattr(SteamAdapter, name, mode._named_record(name)(lambda *args: records.append(args)))
                try:
                    session.game.record_spell_purchased(session.game.p1.spells[0])
                    self.assertEqual(records, [])
                    session.game._seed_mode.achievements = True
                    session.game.record_spell_purchased(session.game.p1.spells[0])
                    self.assertEqual(len(records), 1)
                    for trial in (None, "Weekly"):
                        native = Game.Game(generate_level=False, seed=123, trial_name=trial)
                        self.assertIsNone(mode.seed_state(native))
                        native.record_spell_purchased(session.game.p1.spells[0])
                    self.assertEqual(len(records), 3)
                finally:
                    setattr(SteamAdapter, name, original)

    def test_melee_player_death_does_not_hang_in_seed_mode(self):
        with HeadlessSession(discover()) as session:
            session.reset(1, seed_mode="SPE9SKG9UD")
            rng = random.Random(42)
            for _ in range(150):
                if session.game.gameover or session.game.victory:
                    break
                slots = session.slots()
                action = decode(rng.choice(slots))
                session.step(action)
            with session.scope():
                game = session.game
                if not (game.gameover or game.victory):
                    game.p1.cur_hp = 1
                    game.p1.shields = 0
            for _ in range(50):
                if session.game.gameover or session.game.victory:
                    break
                session.step(decode(PASS_SLOT))
            self.assertTrue(session.game.gameover)

    def test_rift_env_seed_mode_derives_code_and_round_trips_snapshots(self):
        opts = dict(until_realm=None, shaping=True, distance_maps=True, monster_info=True, portal_info=True,
                    auto_preview=True, rift_choice=True, build_choice=True, full_info=True, shop_anytime=True,
                    shrines=True, craft_choice=True, rift_reroll=True, max_steps=200)
        with RiftEnv(seed_mode=True, **opts) as env, RiftEnv(seed_mode=False, **opts) as explicit:
            obs_a, info_a = env.reset(seed=100000)
            code = info_a["seed_mode"]
            with env.session.scope():
                expected_code = load_seed_mode().canonical_seed("100000")
            self.assertEqual(code, expected_code)
            obs_b, info_b = explicit.reset(seed=100000, options={"seed_mode": code})
            obs_c, info_c = explicit.reset(seed=100000, options={"seed_mode": "100000"})
            for left, right in ((obs_a, obs_b), (obs_a, obs_c)):
                self.assertEqual(left.keys(), right.keys())
                for key in left:
                    if key == "rift_previews":
                        self.assertEqual(len(left[key]), len(right[key]))
                    else:
                        np.testing.assert_array_equal(left[key], right[key])
            self.assertEqual(info_b["seed_mode"], code)
            self.assertEqual(info_c["seed_mode"], code)

            rng = random.Random(100)
            for _ in range(400):
                slots = tuple(map(int, np.flatnonzero(info_a["action_mask"])))
                slot = explorer(env.session, slots, rng, chosen_rift=env._chosen_rift)
                if slot not in slots:
                    slot = rng.choice(slots)
                obs_a, _, terminated, truncated, info_a = env.step(slot)
                if env.session.game.level_num == 2 and not env.session.game.deploying:
                    break
                self.assertFalse(terminated or truncated)
            self.assertEqual(env.session.game.level_num, 2)
            self.assertFalse(env.session.game.deploying)

            with env.session.scope():
                payload_fast = snapshot_entry(env, fast=True)
                dill_payload = snapshot_entry(env, fast=False)
            for payload in (payload_fast, dill_payload):
                restore_entry(env, payload)
                self.assertEqual(env.session.game._seed_mode.code, code)
                step_rng = random.Random(999)
                traj_one, slots_seq = [], []
                for _ in range(5):
                    slots = tuple(map(int, np.flatnonzero(env.action_masks())))
                    if not slots:
                        break
                    slot = step_rng.choice(slots)
                    slots_seq.append(slot)
                    o, r, tm, tr, inf = env.step(slot)
                    traj_one.append((o["board"].tobytes(), r, tm, tr, inf.get("seed_mode"),
                                     env.session.game.p1.cur_hp, env.session.game._seed_mode.combat.getstate(),
                                     env.session.game.cur_level.random.getstate()))
                    if tm or tr:
                        break
                restore_entry(env, payload)
                traj_two = []
                for slot in slots_seq:
                    o, r, tm, tr, inf = env.step(slot)
                    traj_two.append((o["board"].tobytes(), r, tm, tr, inf.get("seed_mode"),
                                     env.session.game.p1.cur_hp, env.session.game._seed_mode.combat.getstate(),
                                     env.session.game.cur_level.random.getstate()))
                self.assertEqual(traj_one, traj_two)

            with TemporaryDirectory() as directory:
                dill_path = Path(directory) / "state.dill"
                dill_path.write_bytes(dill_payload)
                child = (
                    "import sys\n"
                    "from pathlib import Path\n"
                    "from riftnet.env import RiftEnv\n"
                    "from riftnet.snapshots import restore_entry\n"
                    "env = RiftEnv(None, until_realm=None, max_steps=200)\n"
                    "env.reset(seed=0)\n"
                    "assert 'mods.SeedMode.SeedMode' not in sys.modules\n"
                    f"restore_entry(env, Path({str(dill_path)!r}).read_bytes())\n"
                    f"assert env.session.game._seed_mode.code == {code!r}\n"
                    "env.close()\n"
                )
                child_env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
                subprocess.run([sys.executable, "-c", child], cwd=directory, env=child_env, check=True)

    def test_baseline_uses_seed_mode_by_default_and_matches_explicit_codes(self):
        installation = discover()
        default_report = baseline.evaluate(installation, ("heuristic",), 100000, 2, 20, 1)
        self.assertTrue(default_report["seed_mode"])
        codes = default_report["seed_mode_codes"]
        self.assertEqual(len(codes), 2)
        with HeadlessSession(installation) as session, session.scope():
            _load_engine(installation)
            mode = load_seed_mode()
            for code, row in zip(codes, default_report["episodes"]):
                self.assertEqual(row["seed"], code)
                self.assertEqual(len(code), mode.CODE_LENGTH)
                self.assertTrue(all(ch in mode.ALPHABET for ch in code))
        replay_report = baseline.evaluate(installation, ("heuristic",), 999999, 1, 20, 1,
                                          seed_mode_codes=(codes[0],))
        self.assertTrue(replay_report["seed_mode"])
        self.assertEqual(replay_report["seed_mode_codes"], [codes[0]])
        self.assertEqual(replay_report["episodes"][0], default_report["episodes"][0])

        vanilla_report = baseline.evaluate(installation, ("heuristic",), 100000, 1, 10, 1, seed_mode=False)
        self.assertFalse(vanilla_report["seed_mode"])
        self.assertNotIn("seed_mode_codes", vanilla_report)
        self.assertEqual(vanilla_report["episodes"][0]["seed"], 100000)

    def test_exam_bank_and_play_arm_support_seed_mode(self):
        import torch
        from riftnet.ppo import build

        installation = discover()
        cfg = {**exam_bank.MODEL_PROFILE, "width": 8, "prior_build": "summoner", "prior_mix": 0.5}
        with TemporaryDirectory(dir=ROOT) as directory:
            temp = Path(directory)
            ckpt = temp / "model.pt"
            torch.save({"config": cfg, "model": build(cfg).state_dict()}, ckpt)
            bank_dir = temp / "bank"
            # Exercise real spawned ProcessPoolExecutor bank worker + manifest recording under seed_mode=True.
            manifest = exam_bank.build_bank(bank_dir, installation, ckpt, size=1, seed=100000,
                                            jobs=1, max_steps=5, max_games=1, seed_mode=True)
            self.assertTrue(manifest["seed_mode"])
            with self.assertRaisesRegex(ValueError, "different checkpoint or build configuration"):
                exam_bank.build_bank(bank_dir, installation, ckpt, size=1, seed=100000,
                                     jobs=1, max_steps=5, max_games=1, seed_mode=False)

            profile = {"model": exam_bank.MODEL_PROFILE, "play": {**exam_bank.PLAY_PROFILE, "start_spell": None}}
            env = exam_bank.init_policy(str(installation.path), str(ckpt), 120, profile,
                                        pin=True, seed_mode=True)
            self.addCleanup(env.close)
            records = []
            with patch.object(
                baseline, "_ppo_slot",
                side_effect=lambda obs, slots, rng, **kw: (
                    s if (s := explorer(env.session, slots, rng, chosen_rift=env._chosen_rift)) in slots else rng.choice(slots)
                ),
            ):
                for current in range(100000, 100006):
                    records = exam_bank._bank_game((bank_dir, current, (2,)))
                    if records:
                        break
            self.assertTrue(records, "explorer should reach realm 2 to capture a Seed Mode bank snapshot")
            state = records[0]
            self.assertIn("seed_mode", state)
            payload = (bank_dir / state["file"]).read_bytes()

            before = random.getstate()
            left = exam.play_arm(env, payload, state, 0, 5, 1, {"Wolf"}, set())
            self.assertEqual(random.getstate(), before)
            exam.play_arm(env, payload, state, 1, 5, 1, {"Wolf"}, set())
            right = exam.play_arm(env, payload, state, 0, 5, 1, {"Wolf"}, set())
            self.assertEqual(left, right)


if __name__ == "__main__":
    if sys.argv[1:] == ["--trace"]:
        print(json.dumps([trace(0), trace(3)], default=str, ensure_ascii=True))
    else:
        unittest.main()
