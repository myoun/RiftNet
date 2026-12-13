"""Command-line entry points for local engine verification."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

from .adapter import EngineError, IllegalAction, decode
from .config import Config
from .install import discover
from . import replay, settings


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _audit(installation, seed: int, steps: int, max_steps: int) -> dict:
    from .env import RiftEnv

    rng = random.Random(seed)
    outcomes, actions = Counter(), Counter()
    env = RiftEnv(installation.path, max_steps=max_steps)
    episode = 0
    try:
        env.reset(seed=seed)
        for index in range(steps):
            slots = env.action_masks().nonzero()[0]
            if not slots.size:
                raise EngineError(f"Empty mask for an active episode at seed {seed + episode}.")
            slot = rng.choice(slots)
            actions[decode(int(slot)).kind] += 1
            try:
                _, _, terminated, truncated, info = env.step(slot)
            except IllegalAction as exc:
                raise EngineError(f"Mask failed at transition {index + 1}, seed {seed + episode}: {exc}") from exc
            if terminated or truncated:
                outcomes[info["outcome"]] += 1
                episode += 1
                if index + 1 < steps:
                    env.reset(seed=seed + episode)
    finally:
        env.close()
    return {"build_id": installation.build_id, "steps": steps, "rejected": 0,
            "actions": dict(actions), "outcomes": dict(outcomes), "start_seed": seed}


REMOVED_TRAIN_OPTIONS = {
    "--boss-practice": "was removed; --curriculum P resumes from saved realm entries instead",
    "--teacher": "was removed (the Lifedrain imitation experiment)",
    "--teacher-coef": "was removed (the Lifedrain imitation experiment)",
    "--teacher-steps": "was removed (the Lifedrain imitation experiment)",
    "--long-credit-rift": "was removed (no kept run used it)",
    "--wide": "was removed (the dilated blocks lost the comparison); old checkpoints that use them no longer load",
    "--no-distance-maps": "was removed (distance maps are always on)",
    "--no-overlap": "was removed; set overlap = false in a preset file to pause the games during updates",
    "--prior-build": "is no longer a flag: set prior_build in a preset file, or take it from the --init checkpoint",
    "--prior-rule": "is no longer a flag: set prior_rule in a preset file, or take it from the --init checkpoint",
}


class _Removed(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        parser.error(f"{option_string} {REMOVED_TRAIN_OPTIONS[option_string]}")


def _default_text(name: str) -> str:
    value = settings.CLI_DEFAULTS.get(name, settings.DEFAULTS[name])
    return f" (default: {value})" if value not in (None, False) else ""


def _add_train(commands, advanced_help: bool) -> None:
    """The `train` options. Each setting that maps to a Config field has no argparse default, so only the flags
    actually given reach the resolver (see settings.py for the precedence)."""
    train = commands.add_parser(
        "train", help="train the masked PPO policy with shaped rewards",
        description="Train the masked PPO policy. Settings come from, highest first: flags, --preset FILE, the --init "
                    "checkpoint (game scope and observations), then the defaults. The resolved values and where each "
                    "came from are written to OUT_DIR/config.json.",
        epilog=None if advanced_help else "Tuning options (rollout, entropy, curriculum shape, ban shape, prior and "
                                          "shop-credit settings) live in preset files; --help-advanced lists them.")
    suppress = argparse.SUPPRESS
    flag = argparse.BooleanOptionalAction

    run = train.add_argument_group("run")
    run.add_argument("--out-dir", type=Path, help="where model.pt, metrics.jsonl and config.json go")
    run.add_argument("--preset", metavar="NAME", help=f"settings file configs/NAME.toml (available: "
                                                      f"{', '.join(settings.available_presets()) or 'none'})")
    run.add_argument("--resume", type=Path, metavar="OUT_DIR",
                     help="continue an interrupted run from OUT_DIR/model.pt to its original total steps")
    run.add_argument("--init", type=Path, help="model.pt to start from; its game scope and observations are inherited")
    run.add_argument("--refresh-desc-table", action="store_true",
                     help="rebuild the description tag table when continuing from a checkpoint whose descriptions changed")
    run.add_argument("--steps", type=_positive, default=suppress, help=f"environment transitions{_default_text('total_steps')}")
    run.add_argument("--envs", type=_positive, default=suppress,
                     help=f"parallel games, one process each{_default_text('envs')}")
    run.add_argument("--lr", type=float, default=suppress, help=f"learning rate, decayed linearly to 0{_default_text('lr')}")
    run.add_argument("--seed", type=int, default=suppress, help="training seed (default: 0)")

    scope = train.add_argument_group("game scope and observations",
                                     "Taken from the --init checkpoint when it stores them; each can be switched "
                                     "off with its --no- form.")
    scope.add_argument("--full-run", action=flag, default=suppress,
                       help="play to death or victory instead of stopping at realm 2")
    scope.add_argument("--max-steps", type=_positive, default=suppress,
                       help=f"decisions allowed per realm{_default_text('max_steps')}")
    scope.add_argument("--start-spell", metavar="NAME|random", default=suppress, help="starting spell (default: Magic Missile)")
    for name, text in (("seed-mode", f"use Seed Mode worlds and RNG{_default_text('seed_mode')}"),
                       ("full-info", "observe statuses, abilities and inventory"),
                       ("monster-info", "observe unit identities and combat stats"),
                       ("portal-info", "observe rift tooltips and allow preview cancellation"),
                       ("auto-preview", "with --portal-info, preview every open rift automatically"),
                       ("rift-choice", "choose a binding rift after clearing"),
                       ("rift-reroll", "allow rerolling open rifts (needs --rift-choice)"),
                       ("build-choice", "choose purchases in shop phases"),
                       ("shop-anytime", "allow zero-turn purchases on the board"),
                       ("shrines", "observe and use shrine menus"),
                       ("craft-choice", "choose equipment crafting components"),
                       ("desc-tags", "encode item descriptions and structured metadata as tags")):
        scope.add_argument(f"--{name}", action=flag, default=suppress, help=text)

    mix = train.add_argument_group("training mix", "Usually set by a preset.")
    mix.add_argument("--curriculum", type=float, metavar="P", default=suppress,
                     help="probability of an episode resuming from a saved realm entry, realm by prioritized "
                          "replay (needs --full-run; at most 0.6)")
    mix.add_argument("--spell-bans", action=flag, default=suppress,
                     help="randomly ban spell purchases, favourites most often (adaptive intensity)")
    mix.add_argument("--pickup-reward", type=float, metavar="R", default=suppress,
                     help="reward per floor item (Memory Orb, Ruby Heart, component) picked up (0.1 works)")
    mix.add_argument("--exam-practice", type=Path, metavar="FILE", default=suppress,
                     help="exam report whose unused or no-benefit items are granted in curriculum episodes")
    mix.add_argument("--id-dropout", type=float, metavar="P", default=suppress,
                     help="episode probability of hiding an item's ID so tags carry the decision")

    advanced = train.add_argument_group("advanced", "Tuning knobs; normally set in a preset file."
                                        if advanced_help else None)
    train.add_argument("--help-advanced", action="store_true", help="also list the tuning options")

    def tune(name, text, **kwargs):
        dest = name.replace("-", "_")
        advanced.add_argument(f"--{name}", default=suppress,
                              help=(text + _default_text(dest)) if advanced_help else suppress, **kwargs)

    tune("rollout", "steps per environment per update", type=_positive)
    tune("entropy", "entropy bonus coefficient", type=float)
    tune("shop-entropy", "shop entropy coefficient (defaults to --entropy)", type=float)
    tune("gamma", "reward discount", type=float)
    tune("gae-lambda", "GAE decay", type=float)
    tune("prior-scale", "shop prior logit multiplier", type=float)
    tune("prior-mix", "probability of drawing a uniform shop prior weight for the episode", type=float)
    tune("prior-weight", "fixed training shop prior weight (0 disables the prior)", type=float)
    tune("shop-gamma", "discount of the separate long-horizon value (shop and rift credit); enables that head", type=float)
    tune("shop-lambda", "GAE decay for long advantages", type=float)
    tune("start-alpha", "with --start-spell random: draw starts with probability proportional to "
                        "(recent mean realm)^-alpha", type=float)
    tune("bonus-practice", "episode probability of random free spell and upgrade practice", type=float)
    tune("forced-prob", "episode probability of random early purchases with build choice", type=float)
    tune("forced-max", "maximum random early purchases per episode", type=_positive)
    tune("curriculum-span", "realms played in a practice episode, the saved realm included", type=_positive)
    tune("curriculum-temperature", "rank prioritization temperature (lower concentrates on hard realms)", type=float)
    tune("curriculum-staleness", "share of realm sampling favouring realms not practiced lately", type=float)
    tune("ban-episode-frac", "fraction of episodes that apply bans", type=float)
    tune("ban-target-top10", "ban intensity target: share of purchases going to the 10 most bought spells", type=float)
    tune("ban-k", "initial ban intensity", type=float)
    tune("exam-practice-frac", "fraction of practice episodes that grant one exam item", type=float)
    tune("id-dropout-ramp", "steps over which ID dropout ramps linearly from 0 to --id-dropout", type=int)

    for option in REMOVED_TRAIN_OPTIONS:
        train.add_argument(option, nargs="?", action=_Removed, default=suppress, help=suppress)


def _cli_settings(args) -> dict:
    """The Config values given as flags (the options without an argparse default only appear when given)."""
    skip = {"total_steps", "until_realm", "init", "exam_practice"}
    values = {name: getattr(args, name) for name in settings.FIELD_NAMES if name not in skip and hasattr(args, name)}
    if hasattr(args, "steps"):
        values["total_steps"] = args.steps
    if hasattr(args, "full_run"):
        values["until_realm"] = None if args.full_run else 2
    if hasattr(args, "exam_practice"):
        values["exam_practice"] = str(args.exam_practice)
    if args.init is not None:
        values["init"] = str(args.init)
    return values


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    advanced_help = "train" in argv and "--help-advanced" in argv
    if advanced_help:
        argv = ["--help" if token == "--help-advanced" else token for token in argv]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-dir", type=Path, help="Rift Wizard 3 installation root")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("probe", help="identify the local Steam build and engine sources")
    record = commands.add_parser("record", help="record a headless run with the heuristic policy")
    record.add_argument("--rift-choice", action="store_true", help="choose a binding rift after clearing")
    record.add_argument("--build-choice", action="store_true", help="choose purchases in shop phases")
    record.add_argument("--seed", type=int, default=42)
    record.add_argument("--max-steps", type=_positive, default=120)
    record.add_argument("--policy", choices=("heuristic", "random"), default="heuristic")
    record.add_argument("--sample-deployment", action="store_true", help="sample a legal deployment tile")
    record.add_argument("--out", type=Path, required=True)
    for name, help_text in (("replay", "replay a trace headlessly and compare states"),
                            ("gui-replay", "replay through the installed Pygame game loop")):
        play = commands.add_parser(name, help=help_text)
        play.add_argument("trace", type=Path)
        play.add_argument("--out", type=Path, help="write the observed trace")
        if name == "gui-replay":
            play.add_argument("--isolate-ui-rng", action="store_true",
                              help="give cosmetic GUI code a separate RNG for comparison")
    advise = commands.add_parser("advise", help="play Rift Wizard 3 with a live policy advisor")
    advise.add_argument("--checkpoint", type=Path, required=True)
    advise.add_argument("--workspace", type=Path, help="persistent directory for advisor saves and settings")
    advise.add_argument("--start-stats", type=Path, metavar="REPORT",
                        help="show per-spell mean realms from a PPO baseline evaluation report")
    advise.add_argument("--top-k", type=_positive, default=5)
    advise.add_argument("--greedy", action="store_true", help="auto-play the highest-probability action")
    advise.add_argument("--prior-weight", type=float,
                        help="override shop prior weight (0 to 1; default: 0 for prior-aware checkpoints)")
    advise.add_argument("--speed", type=float, default=0.3, metavar="SECONDS", help="auto-play delay")
    advise.add_argument("--no-mods", action="store_true", help="skip enabled local mods for this launch")
    advise.add_argument("--seed-mode", metavar="CODE",
                        help="start a Seed Mode run immediately with CODE (empty string for a random seed)")
    advise.add_argument("--no-seed-mode", action="store_true",
                        help="disable the bundled Seed Mode mod for this launch")
    compare = commands.add_parser("compare", help="compare two saved traces")
    compare.add_argument("expected", type=Path)
    compare.add_argument("actual", type=Path)
    audit = commands.add_parser("audit", help="sample Gymnasium masks and check engine acceptance")
    audit.add_argument("--seed", type=int, default=1000)
    audit.add_argument("--steps", type=_positive, default=1000)
    audit.add_argument("--max-steps", type=_positive, default=120)
    validate = commands.add_parser("validate", help="compare a panel of headless and GUI replays")
    validate.add_argument("--rift-choice", action="store_true", help="choose a binding rift after clearing")
    validate.add_argument("--build-choice", action="store_true", help="choose purchases in shop phases")
    validate.add_argument("--seed", type=int, default=0, help="first seed in the panel")
    validate.add_argument("--count", type=_positive, default=100)
    validate.add_argument("--max-steps", type=_positive, default=120)
    validate.add_argument("--jobs", type=_positive, default=4)
    validate.add_argument("--shared-ui-rng", action="store_true", help="keep the GUI and game on a shared RNG")
    validate.add_argument("--out", type=Path, help="write the full JSON report")
    baseline = commands.add_parser("baseline", help="compare fixed policies on shared evaluation seeds")
    baseline.add_argument("--seed", type=int, default=100000, help="first evaluation seed")
    baseline.add_argument("--seed-mode", action="append", metavar="CODE",
                          help="evaluate a specific Seed Mode code (repeat to compare several); "
                               "by default --seed/--count runs in Seed Mode")
    baseline.add_argument("--no-seed-mode", action="store_true",
                          help="use legacy vanilla integer seeds instead of Seed Mode")
    baseline.add_argument("--count", type=_positive, default=500)
    baseline.add_argument("--max-steps", type=_positive,
                          help="decisions allowed per realm (default: the checkpoint's, else 120)")
    baseline.add_argument("--jobs", type=_positive, default=4)
    baseline.add_argument("--policy", action="append",
                          choices=("random", "random_kind", "heuristic", "explorer", "ppo"),
                          help="policy to evaluate; repeat for several (default: random and heuristic)")
    baseline.add_argument("--checkpoint", type=Path, help="model.pt for the ppo policy")
    baseline.add_argument("--full-run", action=argparse.BooleanOptionalAction,
                          help="play to death or victory with SP purchases (default: as the checkpoint was trained)")
    baseline.add_argument("--build", help="comma-separated spells to buy in order in --full-run "
                                          "(default: the fixed build)")
    baseline.add_argument("--prior-weight", type=float, help="fixed episode shop prior weight (0 to 1)")
    baseline.add_argument("--hide-ids", action="store_true",
                          help="hide all item IDs during evaluation to test tag-only generalization")
    baseline.add_argument("--out", type=Path, help="write the full JSON report")
    exam = commands.add_parser("exam", help="measure checkpoint item usage and paired realm outcomes")
    exam.add_argument("--checkpoint", type=Path, required=True)
    exam.add_argument("--bank", type=Path, default=Path("artifacts/exam-bank"))
    exam.add_argument("--build-bank", action="store_true", help="build or resume the bank and exit")
    exam.add_argument("--bank-states-per-realm", type=_positive, default=40)
    exam.add_argument("--bank-seed", type=int, default=100000)
    exam.add_argument("--bank-max-games", type=_positive, default=1200)
    exam.add_argument("--no-seed-mode", action="store_true",
                      help="build the exam bank with legacy vanilla seeds instead of Seed Mode")
    exam.add_argument("--start-stats", type=Path, help="baseline report for fixed start-spell sampling weights in bank build")
    exam.add_argument("--items", choices=("spells", "upgrades", "equipment", "all"), default="spells")
    exam.add_argument("--filter", action="append", default=[], metavar="NAME|KEY:VALUE",
                      help="repeat to intersect name, tag, cost, tier, or equipment-slot filters")
    exam.add_argument("--limit", type=_positive, help="deterministically sample this many matching items")
    exam.add_argument("--states-per-realm", type=_positive, default=4)
    exam.add_argument("--repeats", type=_positive, default=1)
    exam.add_argument("--realms", type=int, choices=(1, 2), default=1)
    exam.add_argument("--max-steps", type=_positive,
                      help="decisions allowed per realm (default: the checkpoint's, else 200)")
    exam.add_argument("--jobs", type=_positive, default=4)
    exam.add_argument("--seed", type=int, default=0, help="seed for the paired runs and state/item selection")
    exam.add_argument("--min-usage", type=float, default=0.01, help="usage threshold for classifying an item as used")
    exam.add_argument("--min-clear-delta", type=float, default=0.05, help="minimum clear-rate effect for helps/hurts")
    exam.add_argument("--out", type=Path, default=Path("artifacts/exam.json"))
    exam.add_argument("--summary", type=Path, help="CSV path (default: --out with the CSV extension)")
    _add_train(commands, advanced_help)

    for command in (record, validate):
        command.add_argument("--full-info", action="store_true", help="observe statuses, abilities and inventory")
    for command in (record, validate, baseline):
        command.add_argument("--shop-anytime", action="store_true", help="allow zero-turn purchases on the board")
        command.add_argument("--craft-choice", action="store_true", help="choose equipment crafting components")
        command.add_argument("--shrines", action="store_true", help="observe and use shrine menus")
        command.add_argument("--bonus-practice", type=float, default=0.0, metavar="P",
                             help="episode probability of random free spell and upgrade practice")
        if command is baseline:
            command.add_argument("--start-spell", metavar="NAME|random|all",
                                 help="starting spell (default: the checkpoint's, else Magic Missile)")
        else:
            command.add_argument("--start-spell", metavar="NAME|random", help="starting spell (default: Magic Missile)")
        command.add_argument("--forced-prob", type=float, default=0.0,
                             help="episode probability of random early purchases with build choice")
        command.add_argument("--forced-max", type=_positive, default=3,
                             help="maximum random early purchases per episode")

    for command in (record, validate):
        command.add_argument("--rift-reroll", action="store_true", help="allow rerolling open rifts (requires --rift-choice)")
    for command in (record, validate):
        command.add_argument("--pin-unit-hashes", action="store_true", help="make engine unit set iteration reproducible")
    for command in (baseline, exam):
        command.add_argument("--no-pin-hashes", action="store_true",
                             help="leave engine unit hashes at their id()-based defaults (results then vary between runs)")

    args = parser.parse_args(argv)
    if args.command in ("advise", "baseline") and args.seed_mode is not None and args.no_seed_mode:
        parser.error("--seed-mode cannot be combined with --no-seed-mode")
    if args.command in ("record", "validate") and args.rift_reroll and not args.rift_choice:
        parser.error("--rift-reroll requires --rift-choice")
    args.argv = argv
    try:
        result = _run(args)
    except (OSError, ValueError, KeyError, EngineError) as exc:
        print(f"riftnet: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=True))
    if args.command == "validate" and result["errors"]:
        return 2
    return int(result.get("matched") is False)


def _log(message) -> None:
    print(message, file=sys.stderr, flush=True)


def _inherited_scope(checkpoint, names, log=_log) -> dict:
    """Values of `names` stored in the checkpoint's config (empty without a checkpoint)."""
    if checkpoint is None:
        return {}
    present, missing = settings.inherited_from(settings.read_checkpoint_config(checkpoint), names)
    settings.describe_inheritance(checkpoint, present, missing, log, what="evaluation settings")
    return present


def _inherit_max_steps(checkpoint, given, default, log=_log) -> int:
    if given is not None:
        return given
    return _inherited_scope(checkpoint, ("max_steps",), log).get("max_steps", default)


def _baseline_scope(args, start_options) -> dict:
    """Realm limit and run length: the flags, else the checkpoint's, else the usual defaults. The start spell stays a
    choice of the evaluation (Magic Missile unless given), so reports stay comparable."""
    present = _inherited_scope(args.checkpoint, ("until_realm", "max_steps"))
    if args.full_run is None:
        until_realm = present.get("until_realm", 2)
    else:
        until_realm = None if args.full_run else 2
    return {"until_realm": until_realm,
            "max_steps": args.max_steps if args.max_steps is not None else present.get("max_steps", 120),
            "start_spell": start_options.get("start_spell")}


def _train(args, installation) -> dict:
    from .ppo import train

    cli = _cli_settings(args)
    command = list(args.argv)
    if args.resume is not None:
        return _resume(args, installation, cli, command)
    if args.out_dir is None:
        raise ValueError("--out-dir is required (or --resume OUT_DIR)")
    preset, preset_file = (settings.load_preset(args.preset) if args.preset else (None, None))
    checkpoint_config = None
    if args.init is not None:
        if not args.init.is_file():
            raise ValueError(f"--init checkpoint not found: {args.init}")
        checkpoint_config = settings.read_checkpoint_config(args.init)
    resolved = settings.resolve_train(cli, preset=preset, preset_name=args.preset, preset_file=preset_file,
                                      checkpoint_config=checkpoint_config,
                                      checkpoint_path=str(args.init) if args.init else None, log=_log)
    for line in resolved.summary_lines():
        _log(f"riftnet: {line}")
    settings.write_run_config(args.out_dir, resolved, command=command)
    return train(str(installation.path), resolved.config, args.out_dir, log=_log,
                 refresh_desc_table=args.refresh_desc_table)


def _resume(args, installation, cli, command) -> dict:
    from dataclasses import asdict, replace

    import torch

    from .ppo import train

    if args.out_dir is not None and args.out_dir.resolve() != args.resume.resolve():
        raise ValueError("--resume continues OUT_DIR in place; drop --out-dir")
    if args.init is not None or args.preset:
        raise ValueError("--resume takes its model and settings from OUT_DIR; drop --init and --preset")
    out_dir = args.resume
    resolved, earlier = settings.load_run(out_dir, _log)
    values, sources = asdict(resolved.config), dict(resolved.sources)
    for name, value in cli.items():
        values[name], sources[name] = value, "cli"
        _log(f"riftnet: resume: {name} = {value} (command line)")
    config = Config(**values)
    settings.check_config(config)
    resolved = settings.Resolved(config, sources, preset=resolved.preset, preset_file=resolved.preset_file,
                                 checkpoint=resolved.checkpoint)
    model_path = out_dir / "model.pt"
    if not model_path.is_file():
        raise ValueError(f"No model.pt in {out_dir} to continue from")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    plan = settings.resume_plan(config, checkpoint, total_steps=cli.get("total_steps"), lr=cli.get("lr"))
    _log(f"riftnet: resume {out_dir}: {plan['steps_done']} of {plan['total_steps']} steps done, "
         f"{plan['remaining']} left; learning rate {plan['segment_lr']:.6g} "
         f"= {plan['lr']:g} * {plan['remaining']}/{plan['total_steps']}, falling linearly to 0")
    note = settings.resumed_note(plan)
    note["command"] = command
    settings.update_run_config(out_dir, resolved, note, legacy_command=["(resumed from a run without config.json)"])
    segment = replace(config, total_steps=plan["remaining"], lr=plan["segment_lr"], init=str(model_path))
    resume = {"steps": plan["steps_done"], "updates": plan["updates_done"], "total_steps": plan["total_steps"],
              "lr": plan["lr"], "init": config.init, "index": len(earlier) + 1}
    return train(str(installation.path), segment, out_dir, log=_log, resume=resume,
                 refresh_desc_table=args.refresh_desc_table)


def _run(args) -> dict:
    if args.command == "compare":
        return replay.compare(replay.read_trace(args.expected), replay.read_trace(args.actual))
    installation = discover(args.game_dir)
    if args.command == "advise":
        from .advisor_launcher import launch

        return launch(installation, args.checkpoint, workspace=args.workspace, top_k=args.top_k,
                      greedy=args.greedy, speed=args.speed, no_mods=args.no_mods, start_stats=args.start_stats,
                      seed_mode=args.seed_mode, enable_seed_mode=not args.no_seed_mode,
                      prior_weight=args.prior_weight)
    if args.command == "probe":
        return {"path": str(installation.path), "build_id": installation.build_id,
                "fingerprint": installation.fingerprint}
    start_options = {key: getattr(args, key) for key in ("start_spell", "forced_prob", "forced_max",
                                                          "shop_anytime", "shrines", "bonus_practice", "craft_choice")
                     if hasattr(args, key)}
    if args.command == "record":
        trace = replay.record(installation, args.seed, args.max_steps, policy=args.policy,
                              sample_deployment=args.sample_deployment, rift_choice=args.rift_choice,
                              rift_reroll=args.rift_reroll, pin_unit_hashes=args.pin_unit_hashes,
                              build_choice=args.build_choice, full_info=args.full_info, **start_options)
        replay.write_trace(args.out, trace)
        return replay.summarize(trace)
    if args.command == "train":
        return _train(args, installation)
    if args.command == "audit":
        return _audit(installation, args.seed, args.steps, args.max_steps)
    if args.command == "exam":
        from .exam import evaluate
        from .exam_bank import build_bank, load_manifest

        def log(message):
            print(message, file=sys.stderr, flush=True)

        max_steps = _inherit_max_steps(args.checkpoint, args.max_steps, 200, log)
        if args.build_bank or not (args.bank / "manifest.json").exists():
            manifest = build_bank(args.bank, installation, args.checkpoint, size=args.bank_states_per_realm,
                                  seed=args.bank_seed, jobs=args.jobs, max_steps=max_steps,
                                  max_games=args.bank_max_games, start_stats=args.start_stats, log=log,
                                  seed_mode=not args.no_seed_mode)
        else:
            manifest = load_manifest(args.bank, installation)
        if args.build_bank:
            return {"bank": str(args.bank), **{key: value for key, value in manifest.items() if key != "states"}}
        return evaluate(installation, args.checkpoint, args.bank, manifest, section=args.items, filters=args.filter,
                        out=args.out, summary=args.summary or args.out.with_suffix(".csv"), limit=args.limit,
                        states_per_realm=args.states_per_realm, repeats=args.repeats, realms=args.realms,
                        jobs=args.jobs, max_steps=max_steps, seed=args.seed,
                        min_usage=args.min_usage, min_delta=args.min_clear_delta, log=log,
                        pin_unit_hashes=not args.no_pin_hashes)
    if args.command in ("validate", "baseline"):
        if args.command == "validate":
            from .validation import validate

            report = validate(installation, args.seed, args.count, args.max_steps, args.jobs,
                              isolate_ui_rng=not args.shared_ui_rng, rift_choice=args.rift_choice,
                              rift_reroll=args.rift_reroll, pin_unit_hashes=args.pin_unit_hashes,
                              build_choice=args.build_choice, full_info=args.full_info, **start_options)
            detail = "results"
        else:
            from .baseline import evaluate

            policies = tuple(dict.fromkeys(args.policy or ("random", "heuristic")))
            scope = _baseline_scope(args, start_options)
            report = evaluate(installation, policies, args.seed, args.count, scope["max_steps"], args.jobs,
                              args.checkpoint, scope["until_realm"],
                              tuple(name.strip() for name in args.build.split(",")) if args.build else None,
                              prior_weight=args.prior_weight, seed_mode_codes=args.seed_mode,
                              pin_unit_hashes=not args.no_pin_hashes, hide_ids=args.hide_ids,
                              seed_mode=not args.no_seed_mode,
                              **{**start_options, "start_spell": scope["start_spell"]})
            detail = "episodes"
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                encoding="utf-8")
        return {key: value for key, value in report.items() if key != detail}

    if args.out and args.out.resolve() == args.trace.resolve():
        raise ValueError("Use a different file for the observed trace.")
    expected = replay.read_trace(args.trace)
    if args.command == "gui-replay":
        from .gui import play_gui

        actual = play_gui(installation, expected, isolate_ui_rng=args.isolate_ui_rng)
    else:
        actual = replay.play(installation, expected)
    if args.out:
        replay.write_trace(args.out, actual)
    return {**replay.summarize(actual), **replay.compare(expected, actual)}
