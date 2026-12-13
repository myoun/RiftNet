"""Persistent, pinned realm-entry states for checkpoint evaluation."""

import atexit
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from . import baseline
from .adapter import SUMMONER_BUILD, starting_spell_pool
from .snapshots import miniboss_names, snapshot_entry


BANK_REALMS = (3, 4, 5, 6)
BANK_VERSION = 1
MODEL_PROFILE = dict(full_info=True, monster_info=True, portal_info=True, auto_preview=True,
                     rift_choice=True, build_choice=True, rift_reroll=True, shop_anytime=True,
                     shrines=True, craft_choice=True)
PLAY_PROFILE = dict(build=list(SUMMONER_BUILD),
                    prior_mix=0.5, forced_prob=0.3, forced_max=3, bonus_practice=0.3,
                    start_spell="random", start_alpha=1.0, boss_practice=0.0)


def checkpoint_id(path):
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_manifest(path, installation):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != BANK_VERSION:
        raise ValueError(f"Unsupported exam bank version: {manifest['version']}")
    if manifest["engine"]["fingerprint"] != installation.fingerprint:
        raise ValueError("Exam bank was recorded on a different engine build")
    return manifest


def init_policy(game_dir, checkpoint, max_steps, profile, pin=True, seed_mode=False):
    options = dict(profile["model"])
    options["prior_mix"] = profile["play"]["prior_mix"]
    baseline._init_worker(game_dir, max_steps, checkpoint, until_realm=None, pin_unit_hashes=pin,
                          model_overrides=options, seed_mode=seed_mode,
                          **{key: profile["play"][key] for key in
                             ("build", "forced_prob", "forced_max", "bonus_practice")})
    env = baseline._env
    env.start_spell = profile["play"]["start_spell"]
    return env


def _init_bank_worker(game_dir, checkpoint, max_steps, profile, recent, seed_mode=True):
    from .ppo import start_weights

    env = init_policy(game_dir, checkpoint, max_steps, profile, seed_mode=seed_mode)
    atexit.register(env.close)
    start = env.start_spell

    def collect_starting_pool(game):
        env.start_pool = starting_spell_pool(game)
        return None

    env.start_spell = collect_starting_pool
    env.reset(seed=0)
    env.start_spell = start
    env.start_weights = start_weights(env.start_pool, recent, profile["play"]["start_alpha"])


def _bank_game(task):
    path, seed, needed = task
    env = baseline._env
    rng = random.Random(seed ^ baseline._POLICY_SALT)
    observation, info = env.reset(seed=seed)
    game, Level = env.session.game, env.session.engine.Level
    player = game.p1
    records = []
    while game.level_num < needed[-1]:
        old_realm = game.level_num
        slots = tuple(map(int, np.flatnonzero(info["action_mask"])))
        slot = baseline._ppo_slot(observation, slots, rng)
        observation, _, terminated, truncated, info = env.step(slot)
        if game.level_num != old_realm and game.level_num in needed and not (terminated or truncated):
            name = f"r{game.level_num}-s{seed}.dill"
            with env.session.scope():
                payload = snapshot_entry(env)
                minibosses = [unit.name for unit in game.cur_level.units
                              if Level.are_hostile(player, unit) and unit.name in miniboss_names()]
            (path / name).write_bytes(payload)
            seed_state = getattr(game, "_seed_mode", None)
            records.append({"id": Path(name).stem, "file": name, "seed": seed, "realm": game.level_num,
                            **({"seed_mode": seed_state.code} if seed_state is not None else {}),
                            "start_spell": env.session.starting_spell, "hp": player.cur_hp, "max_hp": player.max_hp,
                            "sp": player.xp, "spells": [s.name for s in player.spells],
                            "upgrades": [{"spell": buff.prereq.name, "name": buff.name} for buff in player.buffs
                                         if getattr(buff, "prereq", None) is not None],
                            "equipment": [item.name for item in player.equipment], "miniboss_present": bool(minibosses),
                            "minibosses": minibosses, "bytes": len(payload)})
        if terminated or truncated:
            break
    return records


def build_bank(path, installation, checkpoint, *, size, seed, jobs, max_steps, max_games, start_stats=None,
               log=None, seed_mode=True):
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=True)
    source = checkpoint_id(checkpoint)
    profile = {"model": MODEL_PROFILE, "play": PLAY_PROFILE}
    recent = defaultdict(list)
    if start_stats is not None:
        data = json.loads(start_stats.read_text(encoding="utf-8"))
        for row in data["episodes"]:
            if row["policy"] == "ppo" and row.get("start_spell"):
                recent[row["start_spell"]].append(row["realm"])
    settings = {"version": BANK_VERSION, "source_checkpoint": source, "source_profile": profile,
                "source_policy": "sampled_ppo", "python_hash_seed": 0, "pin_unit_hashes": True,
                "seed_mode": seed_mode,
                "engine": {"build_id": installation.build_id, "fingerprint": installation.fingerprint},
                "source_max_steps": max_steps, "seed": seed, "states_requested_per_realm": size,
                "start_stats": checkpoint_id(start_stats) if start_stats else None}
    if (path / "manifest.json").exists():
        prior = load_manifest(path, installation)
        if any(prior.get(key) != value for key, value in settings.items()):
            raise ValueError("Exam bank already has a different checkpoint or build configuration; use another directory")
        if prior["complete"]:
            return prior
    else:
        prior = {"states": [], "games_played": 0, "build_seconds": 0.0}
    records = prior["states"]
    counts = Counter(row["realm"] for row in records)
    played = prior["games_played"]
    started = perf_counter()
    os.environ["PYTHONHASHSEED"] = "0"

    def save():
        records.sort(key=lambda row: (row["realm"], row["seed"]))
        result = {**settings, "complete": all(counts[realm] >= size for realm in BANK_REALMS),
                  "states_per_realm": {str(realm): counts[realm] for realm in BANK_REALMS}, "games_played": played,
                  "build_seconds": round(prior["build_seconds"] + perf_counter() - started, 2),
                  "bank_bytes": sum(row["bytes"] for row in records), "states": records}
        write_json(path / "manifest.json", result)
        return result

    with ProcessPoolExecutor(max_workers=min(jobs, max_games), mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_bank_worker,
                             initargs=(str(installation.path), str(checkpoint.resolve()), max_steps, profile, recent,
                                       seed_mode)) as pool:
        while played < max_games:
            needed = tuple(realm for realm in BANK_REALMS if counts[realm] < size)
            if not needed:
                break
            batch = range(seed + played, seed + min(played + jobs, max_games))
            for entries in pool.map(_bank_game, ((path, current, needed) for current in batch)):
                played += 1
                for row in entries:
                    realm = row["realm"]
                    if counts[realm] < size:
                        records.append(row)
                        counts[realm] += 1
                    else:
                        (path / row["file"]).unlink()
            save()
            if log:
                counts_text = ", ".join(f"realm {realm} {counts[realm]}/{size}" for realm in BANK_REALMS)
                log(f"Exam bank after {played} games: {counts_text}")
    return save()


def select_states(manifest, count, seed):
    selected = []
    for realm in BANK_REALMS:
        choices = [row for row in manifest["states"] if row["realm"] == realm]
        rng = random.Random((seed << 8) ^ realm)
        selected.extend(sorted(rng.sample(choices, min(count, len(choices))), key=lambda row: row["seed"]))
    return selected
