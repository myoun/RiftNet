import contextlib
from dataclasses import asdict
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from riftnet import cli, settings
from riftnet.config import Config


# The config the old command line of artifacts/fi-s11b produced, as the checkpoint stored it
# (boss_practice and the other removed fields included).
FI_S11B_CHECKPOINT_CONFIG = {
    'total_steps': 2483596, 'envs': 16, 'rollout': 256, 'epochs': 4, 'minibatches': 4, 'lr': 0.00020697,
    'gamma': 0.99, 'gae_lambda': 0.95, 'clip': 0.2, 'entropy': 0.01, 'shop_entropy': None, 'value': 0.5,
    'max_grad_norm': 0.5, 'max_steps': 200, 'until_realm': None, 'width': 64, 'seed': 0, 'log_every': 5,
    'overlap': True, 'init': 'artifacts\\fi-s11\\model-paused.pt', 'distance_maps': True, 'wide': False,
    'monster_info': True, 'full_info': True, 'portal_info': True, 'rift_choice': True, 'build_choice': True,
    'shop_anytime': True, 'shrines': True, 'craft_choice': True, 'bonus_practice': 0.3, 'boss_practice': 0.3,
    'auto_preview': True, 'prior_build': 'summoner', 'prior_scale': 12.0, 'prior_rule': 'list', 'prior_mix': 0.5,
    'shop_gamma': 0.999, 'shop_lambda': 0.95, 'long_credit_rift': False, 'start_spell': 'random',
    'start_alpha': 1.0, 'forced_prob': 0.3, 'forced_max': 3, 'teacher': None, 'teacher_coef': 1.0,
    'teacher_steps': None}

# What `train --out-dir artifacts\fi-s11b --steps 2483596 --lr 2.0697e-4 --envs 16 --init ... --full-info --full-run
# --max-steps 200 --monster-info --portal-info --auto-preview --rift-choice --build-choice --prior-build summoner
# --prior-mix 0.5 --shop-gamma 0.999 --start-spell random --forced-prob 0.3 --forced-max 3 --start-alpha 1.0
# --shop-anytime --shrines --bonus-practice 0.3 --craft-choice` made before this change, without --boss-practice.
OLD_FI_S11B = dict(
    total_steps=2483596, envs=16, lr=2.0697e-4, init="artifacts\\fi-s11\\model-paused.pt", full_info=True,
    until_realm=None, max_steps=200, monster_info=True, portal_info=True, auto_preview=True, rift_choice=True,
    build_choice=True, prior_build="summoner", prior_mix=0.5, shop_gamma=0.999, start_spell="random",
    forced_prob=0.3, forced_max=3, start_alpha=1.0, shop_anytime=True, shrines=True, bonus_practice=0.3,
    craft_choice=True)
STEP_14 = dict(curriculum=0.5, spell_bans=True, pickup_reward=0.1, rift_reroll=True, shop_lambda=0.99)
STEP_15 = dict(desc_tags=True, id_dropout=0.15)
PRIOR_ZERO = dict(prior_weight=0.0)
SEED_MODE = dict(seed_mode=True)
RUN_SPECIFIC = dict(total_steps=2483596, lr=2.0697e-4, init="artifacts\\fi-s11\\model-paused.pt")


def parse_train(*argv) -> dict:
    """The flags `riftnet train ARGV` passes to the resolver."""
    seen = []
    with patch.object(cli, "_run", side_effect=lambda args: seen.append(args) or {}):
        cli.main(["train", *argv])
    return cli._cli_settings(seen[0])


class PresetTests(unittest.TestCase):
    def test_full_preset_is_the_fi_s11b_recipe_plus_step_14_and_15(self):
        values, path = settings.load_preset("full")
        self.assertEqual(path.name, "full.toml")
        expected = {**OLD_FI_S11B, **STEP_14, **STEP_15, **PRIOR_ZERO, **SEED_MODE}
        for name in ("total_steps", "lr", "init", "envs"):  # run-specific values or defaults, not in the preset
            expected.pop(name)
        self.assertEqual(values, expected)

    def test_resolved_preset_equals_the_old_command_line_plus_step_14_and_15(self):
        # The old explicit line is the baseline; the preset adds only the step 14, step 15 and seed_mode values.
        old = Config(**OLD_FI_S11B)
        resolved = settings.resolve_train(dict(RUN_SPECIFIC), preset=settings.load_preset("full")[0],
                                          preset_name="full").config
        self.assertEqual(resolved, Config(**{**OLD_FI_S11B, **STEP_14, **STEP_15, **PRIOR_ZERO, **SEED_MODE}))
        different = {key for key, value in asdict(resolved).items() if value != asdict(old)[key]}
        self.assertEqual(different, set(STEP_14) | set(STEP_15) | set(PRIOR_ZERO) | set(SEED_MODE))

    def test_command_line_with_a_preset_parses_the_same_way(self):
        flags = parse_train("--preset", "full", "--out-dir", "x", "--steps", "2483596", "--lr", "2.0697e-4",
                            "--init", "artifacts\\fi-s11\\model-paused.pt")
        self.assertEqual(flags, RUN_SPECIFIC)
        resolved = settings.resolve_train(flags, preset=settings.load_preset("full")[0], preset_name="full")
        self.assertEqual(resolved.config, Config(**{**OLD_FI_S11B, **STEP_14, **STEP_15, **PRIOR_ZERO, **SEED_MODE}))
        self.assertEqual(resolved.sources["curriculum"], "preset")
        self.assertEqual(resolved.sources["prior_weight"], "preset")
        self.assertEqual(resolved.sources["desc_tags"], "preset")
        self.assertEqual(resolved.sources["seed_mode"], "preset")
        self.assertEqual(resolved.sources["lr"], "cli")
        self.assertEqual(resolved.sources["epochs"], "default")

    def test_invalid_presets_are_rejected(self):
        cases = (("nonsense_setting = 1", "unknown setting"), ("init = 'x.pt'", "run-specific"),
                 ("curriculum = 'high'", "wrong type"), ("shrines = 1", "true or false"),
                 ("[table]\nx = 1", "tables"), ("full_run = 'yes'", "true or false"))
        for text, message in cases:
            with self.subTest(text=text), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "bad.toml"
                path.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    settings.load_preset(str(path))
        with self.assertRaisesRegex(ValueError, "available: full"):
            settings.load_preset("missing")

    def test_flat_parser_reads_what_tomllib_would(self):
        text = '''
# comment
name = "a # not a comment"   # trailing comment
count = 1_000
rate = 2.5e-4
flag = true
other = false
single = 'literal'
'''
        self.assertEqual(settings._parse_flat_toml(text, "t"),
                         {"name": "a # not a comment", "count": 1000, "rate": 2.5e-4, "flag": True, "other": False,
                          "single": "literal"})
        with self.assertRaisesRegex(ValueError, "set twice"):
            settings._parse_flat_toml("a = 1\na = 2", "t")

    def test_shipped_presets_agree_between_parsers(self):
        # Python 3.10 has no tomllib; where tomllib or tomli exists, the fallback must read the files the same way.
        toml = None
        for name in ("tomllib", "tomli"):
            try:
                toml = __import__(name)
                break
            except ModuleNotFoundError:
                pass
        for path in settings.PRESET_DIR.glob("*.toml"):
            text = path.read_text(encoding="utf-8")
            flat = settings._parse_flat_toml(text, str(path))
            self.assertTrue(flat)
            if toml is not None:
                self.assertEqual(flat, toml.loads(text))


class PrecedenceTests(unittest.TestCase):
    def test_flag_beats_preset_beats_checkpoint_beats_default(self):
        checkpoint = {"max_steps": 150, "shrines": True, "craft_choice": True, "full_info": True}
        preset = {"max_steps": 200, "shrines": False}
        resolved = settings.resolve_train({"max_steps": 300}, preset=preset, checkpoint_config=checkpoint)
        self.assertEqual((resolved.config.max_steps, resolved.config.shrines, resolved.config.craft_choice,
                          resolved.config.monster_info),
                         (300, False, True, False))
        self.assertEqual(settings.resolve_train({}, preset=preset, checkpoint_config=checkpoint).config.max_steps, 200)
        self.assertEqual(settings.resolve_train({}, checkpoint_config=checkpoint).config.max_steps, 150)
        self.assertEqual(settings.resolve_train({}).config.max_steps, 120)
        self.assertEqual([resolved.sources[name] for name in ("max_steps", "shrines", "craft_choice", "monster_info")],
                         ["cli", "preset", "checkpoint", "default"])

    def test_no_flag_turns_an_inherited_setting_off(self):
        flags = parse_train("--out-dir", "x", "--no-shrines", "--no-full-run")
        config = settings.resolve_train(flags, checkpoint_config=FI_S11B_CHECKPOINT_CONFIG).config
        self.assertFalse(config.shrines)
        self.assertEqual(config.until_realm, 2)
        self.assertTrue(config.craft_choice)

    def test_the_command_line_default_for_envs_and_seed_mode(self):
        resolved = settings.resolve_train({})
        self.assertEqual((resolved.config.envs, resolved.config.seed_mode), (16, True))
        self.assertEqual((Config().envs, Config().seed_mode), (8, False))  # library defaults keep vanilla compatibility

    def test_checkpoint_gives_the_game_scope_and_leaves_training_values_alone(self):
        flags = {"total_steps": 4096, "init": "m.pt"}
        lines = []
        resolved = settings.resolve_train(flags, checkpoint_config=FI_S11B_CHECKPOINT_CONFIG,
                                          checkpoint_path="m.pt", log=lines.append)
        config = resolved.config
        # The episode mix (start_alpha, forced purchases, bonus practice) and the learning rate are the new run's;
        # an older checkpoint without seed_mode keeps the CLI default of seed_mode=True unless flagged off.
        self.assertEqual(config, Config(**{**OLD_FI_S11B, **SEED_MODE, "total_steps": 4096, "init": "m.pt",
                                           "lr": 2.5e-4, "start_alpha": 0.0, "forced_prob": 0.0,
                                           "bonus_practice": 0.0}))
        self.assertEqual(config.shop_lambda, 0.95)
        self.assertEqual(resolved.sources["prior_build"], "checkpoint")
        self.assertEqual(resolved.sources["seed_mode"], "default")
        self.assertEqual(resolved.sources["bonus_practice"], "default")
        self.assertTrue(any("inherited settings from m.pt" in line for line in lines))

    def test_seed_mode_inheritance_and_cli_override(self):
        vanilla_ckpt = {**FI_S11B_CHECKPOINT_CONFIG, "seed_mode": False}
        self.assertFalse(settings.resolve_train({}, checkpoint_config=vanilla_ckpt).config.seed_mode)
        self.assertTrue(settings.resolve_train({}, preset={"seed_mode": True}, checkpoint_config=vanilla_ckpt).config.seed_mode)
        self.assertFalse(settings.resolve_train(parse_train("--no-seed-mode")).config.seed_mode)
        self.assertTrue(settings.resolve_train(parse_train("--seed-mode"), checkpoint_config=vanilla_ckpt).config.seed_mode)

    def test_desc_tags_inherited_while_id_dropout_stays_run_specific(self):
        checkpoint = {"desc_tags": True, "id_dropout": 0.15, "id_dropout_ramp": 500_000}
        resolved = settings.resolve_train({}, checkpoint_config=checkpoint)
        self.assertTrue(resolved.config.desc_tags)
        self.assertEqual(resolved.sources["desc_tags"], "checkpoint")
        self.assertEqual((resolved.config.id_dropout, resolved.config.id_dropout_ramp), (0.0, 1_000_000))
        self.assertEqual(resolved.sources["id_dropout"], "default")
        with self.assertRaisesRegex(ValueError, "id_dropout requires desc_tags"):
            settings.resolve_train({"id_dropout": 0.15})
        with self.assertRaisesRegex(ValueError, "id_dropout must be between 0 and 1"):
            settings.resolve_train({"desc_tags": True, "id_dropout": 1.5})

    def test_turning_on_a_capability_the_checkpoint_lacks_still_works(self):
        flags = parse_train("--out-dir", "x", "--rift-reroll")
        config = settings.resolve_train(flags, checkpoint_config=FI_S11B_CHECKPOINT_CONFIG).config
        self.assertTrue(config.rift_reroll and config.rift_choice)
        with self.assertRaisesRegex(ValueError, "rift_reroll requires rift_choice"):
            settings.resolve_train({"rift_reroll": True})

    def test_old_checkpoints_without_the_fields_fall_back_and_say_so(self):
        lines = []
        old = {"width": 64, "max_steps": 200, "until_realm": None, "monster_info": True}
        config = settings.resolve_train({}, checkpoint_config=old, checkpoint_path="old.pt", log=lines.append).config
        self.assertEqual((config.until_realm, config.max_steps, config.monster_info, config.shrines), (None, 200, True, False))
        self.assertTrue(any("no value for" in line and "shrines" in line for line in lines))

    def test_removed_config_fields_do_not_leak_from_old_checkpoints(self):
        config = settings.resolve_train({}, checkpoint_config=FI_S11B_CHECKPOINT_CONFIG).config
        self.assertFalse(hasattr(config, "boss_practice"))

    def test_command_line_without_deleted_flags_gives_the_old_config(self):
        flags = parse_train(
            "--out-dir", "artifacts\\fi-s11b", "--steps", "2483596", "--lr", "2.0697e-4", "--envs", "16",
            "--init", "artifacts\\fi-s11\\model-paused.pt", "--full-info", "--full-run", "--max-steps", "200",
            "--monster-info", "--portal-info", "--auto-preview", "--rift-choice", "--build-choice",
            "--prior-mix", "0.5", "--shop-gamma", "0.999", "--start-spell", "random", "--forced-prob", "0.3",
            "--forced-max", "3", "--start-alpha", "1.0", "--shop-anytime", "--shrines", "--bonus-practice", "0.3",
            "--craft-choice")
        config = settings.resolve_train(flags).config
        # --prior-build summoner was the only deleted flag among them; the default is what it always was,
        # while the CLI default for seed_mode is True unless --no-seed-mode is given.
        self.assertEqual(config, Config(**{**OLD_FI_S11B, **SEED_MODE, "prior_build": "fixed"}))

    def test_removed_flags_say_what_to_use_instead(self):
        for flag, message in (("--boss-practice", "--curriculum"), ("--teacher", "removed"), ("--wide", "removed"),
                              ("--prior-build", "preset"), ("--no-overlap", "preset"), ("--long-credit-rift", "removed")):
            with self.subTest(flag=flag):
                error = io.StringIO()
                with contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
                    cli.main(["train", "--out-dir", "x", flag, "0.3"] if flag.endswith(("practice", "teacher"))
                             else ["train", "--out-dir", "x", flag])
                self.assertIn(message, error.getvalue())


class RunConfigTests(unittest.TestCase):
    def test_config_json_records_values_and_sources(self):
        resolved = settings.resolve_train({"total_steps": 100}, preset=settings.load_preset("full")[0],
                                          preset_name="full")
        with tempfile.TemporaryDirectory() as directory:
            settings.write_run_config(Path(directory), resolved, command=["train", "--preset", "full"])
            document = json.loads((Path(directory) / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(document["config"], asdict(resolved.config))
            self.assertEqual(document["sources"]["curriculum"], "preset")
            self.assertEqual(document["sources"]["total_steps"], "cli")
            self.assertEqual(document["preset"], "full")
            loaded, resumes = settings.load_run(Path(directory))
            self.assertEqual((loaded.config, loaded.sources, resumes), (resolved.config, resolved.sources, []))

    def test_a_run_without_config_json_resumes_from_its_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.save({"config": FI_S11B_CHECKPOINT_CONFIG, "model": {}, "steps": 2339211}, Path(directory) / "model.pt")
            lines = []
            resolved, resumes = settings.load_run(Path(directory), lines.append)
            self.assertEqual(resolved.config, Config(**{**OLD_FI_S11B, "lr": 2.0697e-4}))
            self.assertTrue(any("no config.json" in line for line in lines))
            self.assertTrue(any("boss_practice" in line for line in lines))
            self.assertFalse(any("teacher" in line for line in lines))
            with self.assertRaisesRegex(ValueError, "Nothing to resume"):
                settings.load_run(Path(directory) / "missing")

    def test_resume_continues_the_linear_schedule(self):
        batch = 16 * 256
        config = Config(total_steps=1000 * batch, lr=2.5e-4, envs=16, rollout=256)
        plan = settings.resume_plan(config, {"steps": 251 * batch, "trained_steps": 250 * batch})
        self.assertEqual((plan["steps_done"], plan["remaining"]), (250 * batch, 750 * batch))
        # The original schedule is lr * (1 - k / U) after k of U updates; the segment starts at that value
        # and a run of the remaining steps then decays it linearly to zero.
        self.assertAlmostEqual(plan["segment_lr"], 2.5e-4 * (1 - 250 / 1000), places=12)
        self.assertAlmostEqual(plan["segment_lr"], 2.5e-4 * plan["remaining"] / config.total_steps, places=12)
        # Older checkpoints only know the transitions collected.
        self.assertEqual(settings.resume_plan(config, {"steps": 251 * batch})["steps_done"], 251 * batch)
        # A second resume works from the original total and learning rate.
        again = settings.resume_plan(config, {"steps": 600 * batch, "trained_steps": 598 * batch})
        self.assertAlmostEqual(again["segment_lr"], 2.5e-4 * (1 - 598 / 1000), places=12)

    def test_resume_can_change_the_total_and_refuses_a_finished_run(self):
        config = Config(total_steps=6_000_000, lr=2.5e-4)
        plan = settings.resume_plan(config, {"steps": 516_404}, total_steps=3_000_000)
        self.assertEqual((plan["remaining"], round(plan["segment_lr"], 8)), (2_483_596, round(2.5e-4 * 2_483_596 / 3_000_000, 8)))
        self.assertAlmostEqual(plan["segment_lr"], 2.0697e-4, places=8)  # the hand-made fi-s11b command
        with self.assertRaisesRegex(ValueError, "already did"):
            settings.resume_plan(config, {"steps": 6_000_001})

    def test_resume_rejects_conflicting_flags(self):
        for flags in (["--out-dir", "elsewhere"], ["--init", "m.pt"], ["--preset", "full"]):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as directory:
                with patch("riftnet.cli.discover"), contextlib.redirect_stderr(io.StringIO()) as error:
                    self.assertEqual(cli.main(["train", "--resume", directory, *flags]), 2)
                self.assertIn("--resume", error.getvalue())


class EvaluationInheritanceTests(unittest.TestCase):
    def test_baseline_takes_run_length_from_the_checkpoint_unless_flagged(self):
        stored = {"until_realm": None, "max_steps": 200, "start_spell": "random"}
        with tempfile.TemporaryDirectory() as directory, patch("riftnet.cli.discover"), \
                patch("riftnet.baseline.evaluate", return_value={}) as evaluate:
            checkpoint = Path(directory) / "model.pt"
            torch.save({"config": stored, "model": {}}, checkpoint)
            base = ["baseline", "--policy", "ppo", "--checkpoint", str(checkpoint)]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as log:
                cli.main(base)
                args = evaluate.call_args
                self.assertEqual((args.args[4], args.args[7]), (200, None))  # max_steps, until_realm
                self.assertIsNone(args.kwargs["start_spell"])  # the start spell is not inherited
                cli.main([*base, "--max-steps", "50", "--no-full-run", "--start-spell", "Wolf"])
                args = evaluate.call_args
                self.assertEqual((args.args[4], args.args[7], args.kwargs["start_spell"]), (50, 2, "Wolf"))
            self.assertIn("evaluation settings from", log.getvalue())

    def test_baseline_without_a_checkpoint_keeps_the_old_defaults(self):
        with patch("riftnet.cli.discover"), patch("riftnet.baseline.evaluate", return_value={}) as evaluate:
            with contextlib.redirect_stdout(io.StringIO()):
                cli.main(["baseline", "--count", "1"])
        args = evaluate.call_args
        self.assertEqual((args.args[4], args.args[7]), (120, 2))
        self.assertTrue(args.kwargs["seed_mode"])

    def test_baseline_and_exam_and_advise_seed_mode_cli_flags(self):
        with patch("riftnet.cli.discover"), patch("riftnet.baseline.evaluate", return_value={}) as evaluate:
            with contextlib.redirect_stdout(io.StringIO()):
                cli.main(["baseline", "--count", "1", "--no-seed-mode"])
            self.assertFalse(evaluate.call_args.kwargs["seed_mode"])
            error = io.StringIO()
            with contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
                cli.main(["baseline", "--seed-mode", "ABC", "--no-seed-mode"])
            self.assertIn("--seed-mode", error.getvalue())

        with patch("riftnet.cli.discover"), patch("riftnet.advisor_launcher.launch", return_value={}) as launch:
            with contextlib.redirect_stdout(io.StringIO()):
                cli.main(["advise", "--checkpoint", "m.pt"])
                self.assertTrue(launch.call_args.kwargs["enable_seed_mode"])
                self.assertIsNone(launch.call_args.kwargs["prior_weight"])
                cli.main(["advise", "--checkpoint", "m.pt", "--no-seed-mode", "--prior-weight", "0.25"])
                self.assertFalse(launch.call_args.kwargs["enable_seed_mode"])
                self.assertEqual(launch.call_args.kwargs["prior_weight"], 0.25)
            error = io.StringIO()
            with contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
                cli.main(["advise", "--checkpoint", "m.pt", "--seed-mode", "ABC", "--no-seed-mode"])
            self.assertIn("--seed-mode", error.getvalue())

    def test_prior_weight_inheritance_cli_override_and_validation(self):
        flags = parse_train("--out-dir", "x", "--prior-weight", "0")
        self.assertEqual(flags, {"prior_weight": 0.0})
        resolved = settings.resolve_train({}, checkpoint_config={**FI_S11B_CHECKPOINT_CONFIG, "prior_weight": 0.0})
        self.assertEqual(resolved.config.prior_weight, 0.0)
        self.assertEqual(resolved.sources["prior_weight"], "checkpoint")
        with self.assertRaisesRegex(ValueError, "prior_weight must be between 0 and 1"):
            settings.resolve_train({"prior_weight": 1.5})

        with tempfile.TemporaryDirectory() as directory:
            ckpt = Path(directory) / "m.pt"
            torch.save({"config": {"max_steps": 50}, "model": {}}, ckpt)
            with patch("riftnet.cli.discover"), patch("riftnet.exam_bank.build_bank", return_value={}) as build_bank:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    cli.main(["exam", "--checkpoint", str(ckpt), "--bank", str(Path(directory) / "b1"), "--build-bank"])
                    self.assertTrue(build_bank.call_args.kwargs["seed_mode"])
                    cli.main(["exam", "--checkpoint", str(ckpt), "--bank", str(Path(directory) / "b2"), "--build-bank", "--no-seed-mode"])
                    self.assertFalse(build_bank.call_args.kwargs["seed_mode"])

    def test_exam_takes_max_steps_from_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            torch.save({"config": {"max_steps": 150}, "model": {}}, checkpoint)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli._inherit_max_steps(checkpoint, None, 200), 150)
                self.assertEqual(cli._inherit_max_steps(checkpoint, 80, 200), 80)
                torch.save({"config": {}, "model": {}}, checkpoint)
                self.assertEqual(cli._inherit_max_steps(checkpoint, None, 200), 200)


if __name__ == "__main__":
    unittest.main()
