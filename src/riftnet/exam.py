"""Compare checkpoint play with and without individual catalog items."""

import atexit
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
from functools import lru_cache
import hashlib
import multiprocessing
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from . import baseline
from .adapter import HeadlessSession, cast_opportunities, decode
from .snapshots import restore_entry
from .exam_bank import BANK_REALMS, checkpoint_id, init_policy, select_states, write_json
from .exam_items import ExamEvents, add_base, add_item, catalog, matches


ITEM_SECTIONS = {"spell": "spells", "upgrade": "upgrades", "equipment": "equipment"}
METRICS = ("opportunities", "casts", "usage_rate", "hits", "hit_rate", "damage_per_realm", "kills_per_realm",
           "effect_trigger_rate", "clear_rate", "death_rate", "hp_lost_per_realm", "steps_to_clear")
BOOTSTRAP_RESAMPLES = 2000
_worker = None


def _seed(exam_seed, state, repeat, stream):
    # Both arms use the same independent stream for acquisition and for play.
    data = f"{exam_seed}:{state['id']}:{repeat}:{stream}".encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


@lru_cache(maxsize=16)
def _payload(path):
    return path.read_bytes()


def _init_worker(game_dir, checkpoint, max_steps, profile, bank, exam_seed, realms, spells, equipment, pin=True,
                 seed_mode=False):
    global _worker
    env = init_policy(game_dir, checkpoint, max_steps, profile, pin=pin, seed_mode=seed_mode)
    atexit.register(env.close)
    env.reset(seed=0)  # Load the engine and canonical observation catalog before reading a snapshot.
    _worker = env, Path(bank), exam_seed, realms, frozenset(spells), frozenset(equipment), pin


def _owned(player):
    return ({f"spell:{spell.name}" for spell in player.spells}
            | {f"upgrade:{buff.prereq.name}:{buff.name}" for buff in player.buffs
               if getattr(buff, "prereq", None) is not None}
            | {f"equipment:{item.name}" for item in player.equipment})


def play_arm(env, payload, state, repeat, exam_seed, realms, spells, equipment, *, base=None, item=None, pin=True):
    session = env.session
    restore_entry(env, payload)
    if not pin:
        # The bank was recorded with pinned unit hashes; units made from here on use id()-based ones.
        session._unit_hash_counter = None
    game = session.game
    if game.level_num != state["realm"]:
        raise ValueError(f"Bank state {state['id']} does not match its manifest realm")
    player = game.p1
    hp_entry = player.cur_hp
    owned = _owned(player)
    events = ExamEvents(env, spells, equipment)
    events.listen(game.cur_level)
    for existing in player.equipment:
        if existing.name in equipment:
            events.watch_equipment(existing)
    add_seed = _seed(exam_seed, state, repeat, "add")
    play_seed = _seed(exam_seed, state, repeat, "play")
    seed_state = getattr(game, "_seed_mode", None)
    with session.scope():
        random.seed(add_seed)
        if seed_state is not None:
            seed_state.combat.seed(add_seed)
            game.cur_level.random.seed(add_seed)
        reason = add_item(game, item, events) if item else add_base(game, base) if base else None
        if reason:
            events.stop()
            return {"skip": reason}
        session._settle()
        random.seed(play_seed)
        if seed_state is not None:
            seed_state.combat.seed(play_seed)
            game.cur_level.random.seed(play_seed)
    env.np_random = np.random.default_rng(play_seed)
    env._observation_revision += 1
    env._update_mask()
    observation = env._observation()
    policy_rng = random.Random(play_seed)
    decisions = 0
    records = []
    active = True
    done = env._realm_steps >= env.max_steps
    while True:
        if active and (game.level_cleared or game.gameover or game.victory or done):
            cleared = bool((game.level_cleared or game.victory) and not game.gameover)
            owned.update(_owned(player))
            records.append({"realm": game.level_num, "cleared": cleared, "steps": decisions,
                            "hp_entry": hp_entry, "hp_exit": max(0, player.cur_hp),
                            "metrics": {":".join(key): dict(values) for key, values in events.metrics.items()},
                            "equipment_effects": {name: dict(counts) for name, counts in events.effects.items()}})
            events.stop()
            active = False
            if len(records) == realms or not cleared:
                break
        if done or game.gameover or game.victory:
            break

        mask = env._mask
        choices = tuple(map(int, np.flatnonzero(mask)))
        slot = baseline._ppo_slot(observation, choices, policy_rng, greedy=True)
        action = decode(slot)
        if active:
            events.mark_decision(action, cast_opportunities(mask))
            decisions += 1
        if action.kind == "deploy" and not active:
            events.reset_realm()
            events.listen(game.next_level)
        observation, _, terminated, truncated, _ = env.step(slot)
        done = terminated or truncated
        if action.kind == "deploy" and not active:
            active = True
            hp_entry, decisions = player.cur_hp, 0
        owned.update(_owned(player))
    return {"realms": records, "dead": bool(game.gameover), "owned": sorted(owned)}


def _run(task):
    state, repeat, base, item = task
    env, bank, seed, realms, spells, equipment, pin = _worker
    if base:
        spells, equipment = {base.tracked_spell}, frozenset()
    elif item:
        spells = {item.tracked_spell} if item.tracked_spell else frozenset()
        equipment = {item.name} if item.kind == "equipment" else frozenset()
    try:
        return play_arm(env, _payload(bank / state["file"]), state, repeat, seed, realms,
                        spells, equipment, base=base, item=item, pin=pin)
    except Exception as exc:
        # One native item/state failure must not discard the rest of a catalog run.
        return {"skip": "run_error", "error": f"{type(exc).__name__}: {exc}"}


def _group(item):
    return item.spell if item.kind == "upgrade" else None


def _per_arm(arm, item, requested_realms):
    metrics, effects = Counter(), Counter()
    key = f"spell:{item.tracked_spell}" if item.tracked_spell else f"equipment:{item.name}"
    for realm in arm["realms"]:
        metrics.update(realm["metrics"].get(key, {}))
        if item.kind == "equipment":
            effects.update(realm["equipment_effects"].get(item.name, {}))
    reached = len(arm["realms"])
    return {"opportunities": metrics["opportunities"], "casts": metrics["casts"], "hits": metrics["hits"],
            "damage": metrics["damage"], "kills": metrics["kills"],
            "damage_per_realm": metrics["damage"] / reached, "kills_per_realm": metrics["kills"] / reached,
            "usage_rate": metrics["casts"] / metrics["opportunities"] if metrics["opportunities"] else 0.0,
            "hit_rate": metrics["hits"] / metrics["casts"] if metrics["casts"] else 0.0,
            "effect_trigger_rate": float(bool(effects)), "equipment_effect_events": dict(effects),
            "clear_rate": sum(realm["cleared"] for realm in arm["realms"]) / requested_realms,
            "death_rate": float(arm["dead"]),
            "hp_lost_per_realm": sum(realm["hp_entry"] - realm["hp_exit"] for realm in arm["realms"]) / reached,
            "steps_to_clear": [realm["steps"] if realm["cleared"] else None for realm in arm["realms"]],
            "owned": item.id in arm["owned"]}


@lru_cache(maxsize=32)
def _bootstrap_indices(seeds):
    return np.random.default_rng(0).integers(seeds, size=(BOOTSTRAP_RESAMPLES, seeds))


def _paired_metric(pairs):
    """Bootstrap paired differences, resampling source seeds to keep repeats/realms clustered."""
    if not pairs:
        return {"with": None, "control": None, "delta": None, "ci95": None, "pairs": 0, "seeds": 0}
    by_seed = defaultdict(list)
    for seed, treatment, control in pairs:
        by_seed[seed].append(treatment - control)
    sizes = np.fromiter((len(values) for values in by_seed.values()), dtype=int)
    deltas = np.fromiter((sum(values) for values in by_seed.values()), dtype=float)
    low = high = None
    if len(by_seed) >= 2:
        # Fixed resampling makes the report repeatable and independent of the worker count.
        indices = _bootstrap_indices(len(sizes))
        means = deltas[indices].sum(axis=1) / sizes[indices].sum(axis=1)
        low, high = map(float, np.quantile(means, [0.025, 0.975]))
    return {"with": round(sum(t for _, t, _ in pairs) / len(pairs), 6),
            "control": round(sum(c for _, _, c in pairs) / len(pairs), 6),
            "delta": round(float(deltas.sum()) / len(pairs), 6),
            "ci95": [round(low, 6), round(high, 6)] if low is not None else None,
            "pairs": len(pairs), "seeds": len(by_seed)}


def _status(usage, clear, min_usage, min_delta):
    if not clear["pairs"]:
        return "unused"
    if clear["ci95"]:
        low, high = clear["ci95"]
        if clear["delta"] >= min_delta and low > 0:
            return "helps"
        if clear["delta"] <= -min_delta and high < 0:
            return "hurts"
    return "used" if usage > 0 and usage >= min_usage else "unused"


def _report_item(item, results, requested_realms, min_usage, min_delta):
    skips, pairs, raw = Counter(), [], []
    for state, repeat, treatment, control in results:
        reason = treatment.get("skip") or control.get("skip")
        if reason:
            skips[reason] += 1
        else:
            pairs.append((state["seed"], _per_arm(treatment, item, requested_realms),
                          _per_arm(control, item, requested_realms)))
        raw.append({"state": state["id"], "repeat": repeat, "with": treatment, "control": control})
    paired = {}
    for metric in METRICS:
        if metric == "steps_to_clear":
            values = [(seed, t, c) for seed, treatment, control in pairs
                      for t, c in zip(treatment[metric], control[metric]) if t is not None and c is not None]
        else:
            values = [(seed, treatment[metric], control[metric]) for seed, treatment, control in pairs]
        paired[metric] = _paired_metric(values)
    totals = {}
    for index, label in ((1, "with"), (2, "control")):
        effects = Counter()
        for pair in pairs:
            effects.update(pair[index]["equipment_effect_events"])
        totals[label] = {metric: sum(pair[index][metric] for pair in pairs)
                         for metric in ("opportunities", "casts", "hits", "damage", "kills")}
        if item.kind == "equipment":
            totals[label]["equipment_effect_events"] = dict(effects)
    opportunities, casts, hits = (totals["with"][metric] for metric in ("opportunities", "casts", "hits"))
    usage = casts / opportunities if opportunities else None
    if item.kind == "equipment":
        usage = paired["effect_trigger_rate"]["with"]
    return {"id": item.id, **asdict(item), "states_tested": len({row["state"] for row in raw
                                                                if "skip" not in row["with"] and "skip" not in row["control"]}),
            "paired_runs": len(pairs), "skips": dict(skips), "usage_rate": usage,
            "hit_rate": hits / casts if casts else None, "totals": totals, "metrics": paired,
            "control_owned_item_pairs": sum(control["owned"] for _, _, control in pairs),
            "status": _status(usage or 0.0, paired["clear_rate"], min_usage, min_delta), "runs": raw}


def _write_summary(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("item", "type", "base_spell", "sp_cost", "recipe_size", "slot", "tags", "states_tested", "paired_runs",
              "usage_rate", "hit_rate", "damage_per_realm", "kills_per_realm", "clear_rate_delta", "clear_ci95_low",
              "clear_ci95_high", "death_rate_delta", "errors", "status")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            metrics = row["metrics"]
            low, high = metrics["clear_rate"]["ci95"] or (None, None)
            writer.writerow({"item": row["name"], "type": row["kind"], "base_spell": row["spell"], "sp_cost": row["cost"],
                             "recipe_size": row["tier"], "slot": row["slot"], "tags": "|".join(row["tags"]),
                             **{key: row[key] for key in ("states_tested", "paired_runs", "usage_rate", "hit_rate", "status")},
                             **{key: metrics[key]["with"] for key in ("damage_per_realm", "kills_per_realm")},
                             "clear_rate_delta": metrics["clear_rate"]["delta"], "clear_ci95_low": low, "clear_ci95_high": high,
                             "death_rate_delta": metrics["death_rate"]["delta"],
                             "errors": row["skips"].get("run_error", 0)})
    temporary.replace(path)


def evaluate(installation, checkpoint, bank, manifest, *, out, summary, section, filters, limit,
             states_per_realm, repeats, realms, jobs, max_steps, seed, min_usage, min_delta, log=None,
             pin_unit_hashes=True):
    """Compare play with and without each item. Unit hashes are pinned by default so repeated runs of a
    checkpoint agree; ``pin_unit_hashes=False`` restores the engine's id()-based set ordering."""
    started = perf_counter()
    if not 0 <= min_usage <= 1 or not 0 <= min_delta <= 1:
        raise ValueError("Status thresholds must be between 0 and 1")
    if out.resolve() == summary.resolve():
        raise ValueError("Use different files for the JSON report and CSV summary")
    selected = select_states(manifest, states_per_realm, seed)
    if {state["realm"] for state in selected} != set(BANK_REALMS):
        raise ValueError("The exam bank must contain at least one state for each target realm")
    with HeadlessSession(installation, pin_unit_hashes=True) as session:
        session.reset(seed=0)
        items = [item for item in catalog(session.game)
                 if (section == "all" or ITEM_SECTIONS[item.kind] == section) and matches(item, filters)]
    if not items:
        raise ValueError("No items match the exam scope")
    if limit and limit < len(items):
        items = sorted(random.Random(seed).sample(items, limit), key=lambda item: item.id)
    groups = {}
    for item in items:
        groups.setdefault(_group(item), item if item.kind == "upgrade" else None)
    trials = [(state, repeat) for state in selected for repeat in range(repeats)]
    spells = [item.name for item in items if item.kind == "spell"]
    equipment = [item.name for item in items if item.kind == "equipment"]
    source = checkpoint_id(checkpoint)
    seed_mode = bool(manifest.get("seed_mode", False))
    os.environ["PYTHONHASHSEED"] = "0"
    with ProcessPoolExecutor(max_workers=min(jobs, len(items) * len(trials)),
                             mp_context=multiprocessing.get_context("spawn"), initializer=_init_worker,
                             initargs=(str(installation.path), str(checkpoint.resolve()), max_steps,
                                       manifest["source_profile"], str(bank.resolve()), seed, realms, spells, equipment,
                                       pin_unit_hashes, seed_mode)) as pool:
        raw_controls = pool.map(_run, ((state, repeat, base, None)
                                      for base in groups.values() for state, repeat in trials))
        controls = {group: [next(raw_controls) for _ in trials] for group in groups}
        control_finished = perf_counter()
        if log:
            log(f"Exam control arms completed: {len(groups) * len(trials)}")
        treatments = pool.map(_run, ((state, repeat, None, item) for item in items for state, repeat in trials), chunksize=2)
        rows = []
        for index, item in enumerate(items, 1):
            results = ((state, repeat, next(treatments), control)
                       for (state, repeat), control in zip(trials, controls[_group(item)]))
            rows.append(_report_item(item, results, realms, min_usage, min_delta))
            if log and (index % 10 == 0 or index == len(items)):
                log(f"Exam items completed: {index}/{len(items)} ({perf_counter() - started:.0f}s)")
        treatment_finished = perf_counter()
    counts = Counter(row["status"] for row in rows)
    report = {"checkpoint": source, "engine": manifest["engine"], "bank": str(bank),
              "bank_source_checkpoint": manifest["source_checkpoint"], "states": selected,
              "scope": {"items": section, "filters": filters, "limit": limit, "states_per_realm": states_per_realm,
                        "repeats": repeats, "realms": realms, "jobs": jobs, "max_steps": max_steps, "seed": seed,
                        "pin_unit_hashes": pin_unit_hashes, "seed_mode": seed_mode},
              "status_thresholds": {"min_usage": min_usage, "min_clear_delta": min_delta, "ci95_excludes_zero": True},
              "status_counts": {status: counts[status] for status in ("unused", "used", "helps", "hurts")},
              "control_runs": len(groups) * len(trials),
              "control_wall_seconds": round(control_finished - started, 2),
              "treatment_wall_seconds": round(treatment_finished - control_finished, 2),
              "failed_pairs": sum(row["skips"].get("run_error", 0) for row in rows), "items": rows}
    _write_summary(summary, rows)
    report["wall_seconds"] = round(perf_counter() - started, 2)
    write_json(out, report)
    return {"report": str(out), "summary": str(summary), "items": len(rows), "states": len(selected),
            "status_counts": report["status_counts"], "control_runs": report["control_runs"], "failed_pairs": report["failed_pairs"],
            "wall_seconds": report["wall_seconds"]}
