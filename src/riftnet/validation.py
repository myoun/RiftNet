"""Compare seeded headless and GUI runs in independent Python processes."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .adapter import DECISION_ACTIONS, SHOP_ACTIONS, EngineError
from .install import Installation
from .replay import read_trace


def _run(command: list[str], installation: Installation, env: dict, *, mismatch_ok: bool = False) -> dict:
    args = [sys.executable, "-m", "riftnet", "--game-dir", str(installation.path), *command]
    try:
        run = subprocess.run(args, capture_output=True, encoding="utf-8", env=env, timeout=90)
    except subprocess.TimeoutExpired as exc:
        raise EngineError(f"{command[0]} timed out after {exc.timeout:g} seconds.") from exc
    if run.returncode != 0 and not (mismatch_ok and run.returncode == 1 and run.stdout):
        details = run.stderr.strip() or run.stdout.strip()
        raise EngineError(f"{command[0]} exited with code {run.returncode}. {details}")
    return json.loads(run.stdout)


def _coverage(trace: dict) -> list[str]:
    states = [trace["initial"], *(step["state"] for step in trace["steps"])]
    last = states[-1]
    seen = []
    if any(state["cleared"] for state in states):
        seen.append("first_floor_clear")
    if any(state["phase"] == "deploy" for state in states):
        seen.append("portal_entry")
    if any(spell["charges"] == 0 for state in states for spell in state["player"]["spells"]):
        seen.append("charges_exhausted")
    if last["realm"] >= 2:
        seen.append("deployment")
    elif last["phase"] in ("death", "victory"):
        seen.append(last["phase"])
    else:
        seen.append("step_limit")
    actions = {step["action"]["kind"] for step in trace["steps"]}
    seen.extend(kind for kind in DECISION_ACTIONS if kind in actions)
    for before, step in zip(states, trace["steps"]):
        kind, after = step["action"]["kind"], step["state"]
        completed = kind == "component_pick" and before.get("craft_selection") and not after.get("craft_selection")
        purchase = kind in SHOP_ACTIONS and kind != "shop_done" and not after.get("craft_selection")
        if purchase or completed:
            if before["phase"] == "combat" and not before["cleared"]:
                seen.append("combat_purchase")
            if before["phase"] == "deploy":
                seen.append("deployment_purchase")
        if completed:
            seen.append("craft_complete")
        if kind == "shrine_pick":
            menu = before.get("shrine")
            remaining = after.get("shrine")
            if menu and (not remaining or remaining["stage"] <= menu["stage"]):
                seen.append("shrine_purchase")
    return list(dict.fromkeys(seen))


def validate(installation: Installation, seed: int, count: int, max_steps: int, jobs: int, *,
             isolate_ui_rng: bool = True, rift_choice: bool = False, build_choice: bool = False,
             full_info: bool = False, start_spell: str | None = None, forced_prob: float = 0.0, forced_max: int = 3,
             shop_anytime: bool = False, shrines: bool = False, bonus_practice: float = 0.0,
             craft_choice: bool = False, rift_reroll: bool = False, pin_unit_hashes: bool = False) -> dict:
    from .env import validate_forced_options

    validate_forced_options(build_choice or shop_anytime or craft_choice, forced_prob, forced_max)
    if rift_reroll and not rift_choice:
        raise ValueError("rift_reroll requires rift_choice")
    flags = [f"--{name}" for name, enabled in
             (("rift-choice", rift_choice), ("build-choice", build_choice), ("full-info", full_info),
              ("shop-anytime", shop_anytime), ("shrines", shrines), ("craft-choice", craft_choice),
              ("rift-reroll", rift_reroll), ("pin-unit-hashes", pin_unit_hashes)) if enabled]
    if bonus_practice:
        flags.extend(("--bonus-practice", str(bonus_practice)))
    if start_spell is not None:
        flags.extend(("--start-spell", start_spell))
    if forced_prob or forced_max != 3:
        flags.extend(("--forced-prob", str(forced_prob), "--forced-max", str(forced_max)))
    env = {**os.environ, "PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8",
           "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"}
    with TemporaryDirectory(prefix="riftnet-validation-") as directory:
        def verify(current_seed: int) -> dict:
            policy = "random" if current_seed % 4 == 0 else "heuristic"
            row = {"seed": current_seed, "policy": policy}
            path = Path(directory) / f"{current_seed}.json"
            try:
                recorded = _run(["record", "--seed", str(current_seed), "--max-steps", str(max_steps),
                                 "--policy", policy, "--sample-deployment", "--out", str(path), *flags], installation, env)
                trace = read_trace(path)
                row["coverage"] = _coverage(trace)
                if craft_choice:
                    states = [trace["initial"], *(step["state"] for step in trace["steps"])]
                    row["max_components_held"] = max(len(state["player"]["components"]) for state in states)
                row["recorded_steps"] = recorded["steps"]
                args = ["gui-replay", str(path)]
                if isolate_ui_rng:
                    args.append("--isolate-ui-rng")
                result = _run(args, installation, env, mismatch_ok=True)
            except (EngineError, OSError, ValueError) as exc:
                return {**row, "status": "error", "error": str(exc)}
            if result["matched"]:
                return {**row, "status": "matched"}
            difference = {key: result[key] for key in ("step", "action", "path", "expected", "actual",
                                                        "missing_from", "expected_error", "actual_error") if key in result}
            return {**row, "status": "mismatch", "first_difference": difference}

        with ThreadPoolExecutor(max_workers=min(jobs, count)) as pool:
            rows = list(pool.map(verify, range(seed, seed + count)))

    counts = Counter(row["status"] for row in rows)
    coverage = Counter(event for row in rows if row["status"] == "matched" for event in row["coverage"])
    return {"build_id": installation.build_id, "fingerprint": installation.fingerprint,
            "gui_mode": "isolated_ui_rng" if isolate_ui_rng else "shared_ui_rng",
            **({"pin_unit_hashes": True} if pin_unit_hashes else {}),
            "start_seed": seed, "count": count, "max_steps": max_steps, "hash_seed": 0,
            "matched": counts["matched"] == count, "matches": counts["matched"],
            "mismatches": counts["mismatch"], "errors": counts["error"], "matched_coverage": dict(coverage),
            "first_mismatch": next((row for row in rows if row["status"] == "mismatch"), None),
            "first_error": next((row for row in rows if row["status"] == "error"), None), "results": rows}
