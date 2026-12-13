"""Where a training run's settings come from, and how an interrupted run is continued.

Precedence for ``riftnet train`` (highest first):

1. flags given on the command line,
2. the ``--preset`` file (``configs/NAME.toml``),
3. the ``--init`` checkpoint's stored config, for the game-scope and observation settings in ``INHERITED``,
4. the built-in defaults.

Every run writes the resolved values and their sources to ``<out-dir>/config.json``; ``--resume`` reads it.
"""

from dataclasses import asdict, fields
import json
from pathlib import Path
import re
import time
import types
import typing

from .config import Config

CONFIG_FILE = "config.json"
PRESET_DIR = Path(__file__).resolve().parents[2] / "configs"
SOURCES = ("default", "checkpoint", "preset", "cli")

# Settings that decide what the model sees and can do (and the prior its shop head starts from).
# `train --init CKPT` and the evaluation commands take them from the checkpoint's stored config.
INHERITED = ("until_realm", "max_steps", "start_spell", "seed_mode", "full_info", "monster_info", "portal_info",
             "auto_preview", "rift_choice", "rift_reroll", "build_choice", "shop_anytime", "shrines",
             "craft_choice", "prior_build", "prior_rule", "prior_scale", "prior_mix", "prior_weight", "shop_gamma",
             "distance_maps", "width", "desc_tags")
# Defaults of the command line that differ from the dataclass defaults.
CLI_DEFAULTS = {"envs": 16, "seed_mode": True}
# Names accepted in preset files besides the Config fields.
ALIASES = {"steps": "total_steps"}
# Run-specific values a preset must not carry.
NOT_IN_PRESETS = ("init",)

FIELD_NAMES = tuple(field.name for field in fields(Config))
DEFAULTS = asdict(Config())


# ---------------------------------------------------------------- preset files

def _parse_value(text: str, where: str):
    text = text.strip()
    if text in ("true", "false"):
        return text == "true"
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        body = text[1:-1]
        return json.loads(text) if text[0] == '"' else body
    try:
        return int(text.replace("_", ""), 10)
    except ValueError:
        pass
    try:
        return float(text.replace("_", ""))
    except ValueError:
        raise ValueError(f"{where}: cannot read the value {text!r}") from None


def _parse_flat_toml(text: str, where: str) -> dict:
    """The flat `key = value` subset of TOML (booleans, numbers, strings, comments).

    Python 3.10 has no ``tomllib``; this reads preset files when neither ``tomllib`` nor ``tomli`` is installed.
    """
    result = {}
    for number, line in enumerate(text.splitlines(), 1):
        stripped = re.sub(r"""^((?:[^#"']|"(?:[^"\\]|\\.)*"|'[^']*')*)#.*$""", r"\1", line).strip()
        if not stripped:
            continue
        if stripped.startswith("["):
            raise ValueError(f"{where}:{number}: tables and arrays are not supported in presets")
        key, separator, value = stripped.partition("=")
        key = key.strip()
        if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", key):
            raise ValueError(f"{where}:{number}: expected `name = value`")
        if key in result:
            raise ValueError(f"{where}:{number}: {key} is set twice")
        result[key] = _parse_value(value, f"{where}:{number}")
    return result


def read_toml(path: Path) -> dict:
    text = path.read_text(encoding="utf-8-sig")
    try:
        import tomllib as toml
    except ModuleNotFoundError:
        try:
            import tomli as toml
        except ModuleNotFoundError:
            return _parse_flat_toml(text, str(path))
    try:
        return toml.loads(text)
    except toml.TOMLDecodeError as exc:
        raise ValueError(f"{path}: {exc}") from None


def available_presets() -> list[str]:
    return sorted(path.stem for path in PRESET_DIR.glob("*.toml"))


def preset_path(name: str) -> Path:
    candidate = Path(name)
    if candidate.suffix == ".toml" and candidate.is_file():
        return candidate
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError(f"Preset names are plain words, got {name!r}")
    path = PRESET_DIR / f"{name}.toml"
    if not path.is_file():
        raise ValueError(f"No preset {name!r} (looked for {path}); available: {', '.join(available_presets()) or 'none'}")
    return path


def _field_type(name: str):
    return {field.name: field.type for field in fields(Config)}[name]


def coerce(name: str, value, where: str):
    """Check a value from a preset or config.json against the type of the Config field."""
    kind = _field_type(name)
    options = set(typing.get_args(kind)) if isinstance(kind, types.UnionType) else {kind}
    if value is None and type(None) in options:
        return None
    options.discard(type(None))
    if bool in options:
        if not isinstance(value, bool):
            raise ValueError(f"{where}: {name} must be true or false")
        return value
    if isinstance(value, bool):
        raise ValueError(f"{where}: {name} must not be true or false")
    if float in options and isinstance(value, (int, float)):
        return float(value)
    if int in options and isinstance(value, int):
        return value
    if str in options and isinstance(value, str):
        return value
    raise ValueError(f"{where}: {name} has the wrong type ({type(value).__name__})")


def load_preset(name: str) -> tuple[dict, Path]:
    """The Config values a preset sets, as {field: value}."""
    path = preset_path(name)
    raw = read_toml(path)
    values = {}
    for key, value in raw.items():
        field = key.replace("-", "_")
        where = str(path)
        if field == "full_run":
            if not isinstance(value, bool):
                raise ValueError(f"{where}: full_run must be true or false")
            values["until_realm"] = None if value else 2
            continue
        field = ALIASES.get(field, field)
        if field not in FIELD_NAMES:
            raise ValueError(f"{where}: unknown setting {key!r}")
        if field in NOT_IN_PRESETS:
            raise ValueError(f"{where}: {key} is run-specific; give it on the command line")
        values[field] = coerce(field, value, where)
    return values, path


# ---------------------------------------------------------------- checkpoints

def read_checkpoint_config(path) -> dict:
    import torch

    return dict(torch.load(path, map_location="cpu", weights_only=True)["config"])


def inherited_from(checkpoint_config: dict, names=INHERITED) -> tuple[dict, list[str]]:
    """The values of `names` the checkpoint's config stores, and the names it has no value for."""
    present = {name: checkpoint_config[name] for name in names if name in checkpoint_config}
    return present, [name for name in names if name not in checkpoint_config]


def describe_inheritance(path, present: dict, missing: list[str], log, *, what="settings") -> None:
    shown = ", ".join(f"{name}={value}" for name, value in present.items())
    log(f"riftnet: {what} from {path}: {shown or 'none'}")
    if missing:
        log(f"riftnet: the checkpoint's stored config has no value for {', '.join(missing)}; "
            "those keep the flags given or the usual defaults")


# ---------------------------------------------------------------- resolution

class Resolved:
    """A training Config together with where each of its values came from."""

    def __init__(self, config: Config, sources: dict, *, preset: str | None = None, preset_file: str | None = None,
                 checkpoint: str | None = None):
        self.config, self.sources = config, sources
        self.preset, self.preset_file, self.checkpoint = preset, preset_file, checkpoint

    def summary_lines(self) -> list[str]:
        lines = []
        for source in ("cli", "preset", "checkpoint"):
            names = [name for name in FIELD_NAMES if self.sources[name] == source]
            if names:
                label = {"cli": "command line", "preset": f"preset {self.preset}",
                         "checkpoint": f"checkpoint {self.checkpoint}"}[source]
                lines.append(f"settings from {label}: " + ", ".join(f"{n}={getattr(self.config, n)}" for n in names))
        return lines


def check_config(config: Config) -> None:
    if config.rift_reroll and not config.rift_choice:
        raise ValueError("rift_reroll requires rift_choice")
    if config.prior_weight is not None and not 0 <= config.prior_weight <= 1:
        raise ValueError("prior_weight must be between 0 and 1")
    if not 0 <= config.id_dropout <= 1:
        raise ValueError("id_dropout must be between 0 and 1")
    if config.id_dropout_ramp < 0:
        raise ValueError("id_dropout_ramp must be non-negative")
    if config.id_dropout > 0 and not config.desc_tags:
        raise ValueError("id_dropout requires desc_tags")


def resolve_train(cli: dict, *, preset: dict | None = None, preset_name: str | None = None,
                  preset_file: Path | None = None, checkpoint_config: dict | None = None,
                  checkpoint_path: str | None = None, log=lambda line: None) -> Resolved:
    """Merge defaults < checkpoint < preset < command line (``cli`` holds only the flags actually given)."""
    values, sources = dict(DEFAULTS), dict.fromkeys(FIELD_NAMES, "default")
    for name, value in CLI_DEFAULTS.items():
        values[name] = value
    layers = []
    if checkpoint_config is not None:
        present, missing = inherited_from(checkpoint_config)
        layers.append(("checkpoint", present))
        describe_inheritance(checkpoint_path, present, missing, log, what="inherited settings")
    if preset:
        layers.append(("preset", preset))
    layers.append(("cli", cli))
    for source, layer in layers:
        for name, value in layer.items():
            values[name], sources[name] = value, source
    config = Config(**values)
    check_config(config)
    return Resolved(config, sources, preset=preset_name, preset_file=str(preset_file) if preset_file else None,
                    checkpoint=checkpoint_path)


# ---------------------------------------------------------------- config.json and resuming

def write_run_config(out_dir: Path, resolved: Resolved, *, command: list[str], resumes: list | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    document = {"format": 1, "config": asdict(resolved.config), "sources": resolved.sources,
                "preset": resolved.preset, "preset_file": resolved.preset_file,
                "inherited_from": resolved.checkpoint, "command": command, "resumes": resumes or []}
    path = out_dir / CONFIG_FILE
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def update_run_config(out_dir: Path, resolved: Resolved, note: dict, *, legacy_command: list[str]) -> Path:
    """Record a resume in config.json (created for runs that predate it), keeping the original command."""
    path = out_dir / CONFIG_FILE
    document = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"command": legacy_command, "resumes": []}
    document.update({"format": 1, "config": asdict(resolved.config), "sources": resolved.sources,
                     "preset": resolved.preset, "preset_file": resolved.preset_file,
                     "inherited_from": resolved.checkpoint})
    document["resumes"] = [*document.get("resumes", []), note]
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def _config_from(values: dict, where: str) -> tuple[Config, list[str]]:
    # Only the switches that made a difference; teacher_coef and teacher_steps are meaningless without a teacher.
    dropped = [name for name in ("boss_practice", "teacher", "long_credit_rift", "wide") if values.get(name)]
    kept = {name: coerce(name, value, where) for name, value in values.items() if name in FIELD_NAMES}
    return Config(**kept), dropped


def load_run(out_dir: Path, log=lambda line: None) -> tuple[Resolved, list]:
    """The settings of an earlier run in ``out_dir``: its config.json, or for older runs the config stored in model.pt.

    Returns the resolved settings and the resumes already recorded.
    """
    path = out_dir / CONFIG_FILE
    if path.is_file():
        document = json.loads(path.read_text(encoding="utf-8"))
        config, _ = _config_from(document["config"], str(path))
        sources = {name: document["sources"].get(name, "default") for name in FIELD_NAMES}
        resolved = Resolved(config, sources, preset=document.get("preset"), preset_file=document.get("preset_file"),
                            checkpoint=document.get("inherited_from"))
        return resolved, list(document.get("resumes", []))
    model = out_dir / "model.pt"
    if not model.is_file():
        raise ValueError(f"Nothing to resume in {out_dir}: it has neither {CONFIG_FILE} nor model.pt")
    stored = read_checkpoint_config(model)
    config, dropped = _config_from(stored, str(model))
    if dropped:
        log(f"riftnet: the run used options that no longer exist ({', '.join(dropped)}); continuing without them")
    log(f"riftnet: {out_dir} has no {CONFIG_FILE} (it predates it); using the config stored in {model.name}, "
        "which is what its command line produced")
    sources = dict.fromkeys(FIELD_NAMES, "checkpoint")
    return Resolved(config, sources, checkpoint=str(model)), []


def resume_plan(config: Config, checkpoint: dict, *, total_steps: int | None = None, lr: float | None = None) -> dict:
    """How to continue a run that stopped at ``checkpoint`` (a loaded model.pt).

    Training decays the learning rate linearly to zero over the run: update k of U uses
    ``lr * (1 - (k - 1) / U)``. After ``done`` steps the rest of that schedule starts at
    ``lr * remaining / total`` and falls to zero over ``remaining`` steps, which is what a run of
    ``--steps remaining --lr lr*remaining/total`` does. ``total_steps`` and ``lr`` may replace the stored ones
    (a new total, as when a long run is cut short).
    """
    total = total_steps if total_steps is not None else config.total_steps
    base_lr = lr if lr is not None else config.lr
    # Steps the weights were trained on; older checkpoints only count the transitions collected (a batch or two more).
    done = checkpoint.get("trained_steps", checkpoint["steps"])
    remaining = total - done
    if remaining < 1:
        raise ValueError(f"The run already did {done} of its {total} steps; raise --steps to continue it")
    return {"total_steps": total, "lr": base_lr, "steps_done": done, "remaining": remaining,
            "segment_lr": base_lr * remaining / total,
            "updates_done": checkpoint.get("updates", 0)}


def resumed_note(plan: dict) -> dict:
    return {"at_steps": plan["steps_done"], "remaining_steps": plan["remaining"], "total_steps": plan["total_steps"],
            "lr": plan["lr"], "segment_lr": plan["segment_lr"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
