"""Compare original and optimized RiftEnv in isolated Python processes."""
import argparse
from contextlib import contextmanager
import importlib.util
from itertools import count
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import struct
import subprocess
import sys
from time import perf_counter


def snapshot(value):
    import numpy as np

    if isinstance(value, np.ndarray):
        return [value.dtype.str, list(value.shape), hashlib.sha256(value.tobytes()).hexdigest()]
    if isinstance(value, dict):
        return {key: snapshot(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [snapshot(item) for item in value]
    if isinstance(value, float):
        return struct.pack("!d", value).hex()
    return value


def compare(expected, actual, path):
    if isinstance(expected, dict) and isinstance(actual, dict):
        assert expected.keys() == actual.keys(), path
        for key in expected:
            compare(expected[key], actual[key], f"{path}.{key}")
    elif isinstance(expected, list) and isinstance(actual, list):
        assert len(expected) == len(actual), path
        for index, (left, right) in enumerate(zip(expected, actual)):
            compare(left, right, f"{path}[{index}]")
    else:
        assert type(expected) is type(actual) and expected == actual, (path, expected, actual)


def benchmark_hooks():
    import riftnet.adapter as adapter
    import riftnet.env as api
    import riftnet.full_info as detail
    import riftnet.tactical as tactical

    totals = defaultdict(float)
    children = [0.0]

    def wrap(owner, name, label):
        original = getattr(owner, name)

        def timed(*args, **kwargs):
            bucket = label(*args, **kwargs) if callable(label) else label
            children.append(0.0)
            start = perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = perf_counter() - start
                totals[bucket] += elapsed - children.pop()
                children[-1] += elapsed

        setattr(owner, name, timed)

    def legal_phase(game, *args, **kwargs):
        for flag in ("shopping", "choosing_rift"):
            if kwargs.get(flag):
                return "legal_" + flag
        return "legal_deploy" if game.deploying else "legal_combat"

    for name, label in (("_step", "engine"), ("_manage", "manage"), ("reset", "engine_reset")):
        wrap(adapter.HeadlessSession, name, label)
    wrap(api, "legal_actions", legal_phase)
    wrap(api, "preview_open_rifts", "auto_preview")
    wrap(api, "observe_full_info", "full_info_other")
    for name in ("unit_info", "statuses", "monster_spell_info", "spell_info"):
        wrap(detail, name, name)
    for name, label in (("_observation", "observation_other"), ("_observe_units", "monster"),
                        ("_phi", "phi"), ("_info", "info"), ("reset", "reset_other"),
                        ("_observe_board", "board"), ("_board_distances", "distance"),
                        ("_observe_portals", "portals"), ("_observe_rift_previews", "rift_previews_other"),
                        ("_refresh_shop", "shop"), ("_set_legal_mask", "mask_other"),
                        ("_step_phase", "phase_other"), ("step", "step_other")):
        wrap(api.RiftEnv, name, label)
    wrap(tactical.TacticalOverlay, "observe", "tactical_other")
    wrap(tactical.TacticalOverlay, "_compute", "tactical_threat")
    if hasattr(tactical.TacticalOverlay, "_line_of_sight"):
        wrap(tactical.TacticalOverlay, "_line_of_sight", "tactical_los")
    else:
        import numpy as np

        compute = tactical.TacticalOverlay._compute

        def compute_with_timed_sight(self, level, player, Level, position):
            start = perf_counter()
            if position not in self.sight:
                self.sight[position] = np.array(
                    [level.can_see(*position, x, y) for y in range(adapter.LEVEL_SIZE)
                     for x in range(adapter.LEVEL_SIZE)],
                    dtype=np.bool_,
                )
            elapsed = perf_counter() - start
            totals["tactical_los"] += elapsed
            children[-1] += elapsed
            return compute(self, level, player, Level, position)

        tactical.TacticalOverlay._compute = compute_with_timed_sight
    return totals


def stabilize_unit_hashes():
    """Apply identical hashing to both source trees, including old releases."""
    from riftnet.adapter import HeadlessSession

    path = Path(__file__).resolve().parents[1] / "src/riftnet/unit_hashes.py"
    spec = importlib.util.spec_from_file_location("comparison_unit_hashes", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reset = HeadlessSession.reset
    scope = HeadlessSession.scope

    @contextmanager
    def stable_scope(self):
        with scope(self), module.unit_hash_scope(getattr(self, "_comparison_counter", None)):
            yield

    def stable_reset(self, *args, **kwargs):
        import riftnet.adapter as adapter

        self._comparison_counter = count()
        load = adapter._load_engine

        def patched_load(*args, **kwargs):
            engine = load(*args, **kwargs)
            module.install_unit_hashes(engine.Level.Unit)
            return engine

        adapter._load_engine = patched_load
        try:
            return reset(self, *args, **kwargs)
        finally:
            adapter._load_engine = load

    HeadlessSession.scope = stable_scope
    HeadlessSession.reset = stable_reset


def worker(args):
    import numpy as np
    import riftnet
    from riftnet.adapter import ABORT_DEPLOY, FIXED_BUILD, decode
    from riftnet.env import RiftEnv
    from riftnet.policies import explorer

    assert Path(riftnet.__file__).resolve().is_relative_to(Path(args.source).resolve())
    print(f"{args.worker}: {riftnet.__file__}", flush=True)
    timing = benchmark_hooks() if args.benchmark else defaultdict(float)
    if not args.eval:
        stabilize_unit_hashes()
    if args.checkpoint and args.worker == "record":
        import torch
        import riftnet.baseline as baseline
        from riftnet.ppo import load

        torch.set_num_threads(1)
        baseline._model = load(args.checkpoint, "cpu")
    stats = defaultdict(int)
    recording = args.worker == "record"
    battle_build = ("Poison Sting", "Melt", "Thunder Strike", "Healing Light", "Death Bolt",
                    *FIXED_BUILD[5:])
    with args.trace.open("w" if recording else "r", encoding="utf-8") as stream:
        def check(state, action=None):
            if args.eval:
                if action is not None:
                    stream.write(json.dumps([episode, action, snapshot(state)]) + "\n")
                return
            if args.benchmark:
                if not recording and args.full_config and action is None:
                    assert json.loads(stream.readline())[0] is None
                if recording:
                    if action is not None:
                        stream.write(json.dumps(action) + "\n")
                return
            actual = snapshot(state)
            actual.append(hashlib.sha256(pickle.dumps(env.session._rng)).hexdigest())
            if recording:
                stream.write(json.dumps([action, actual]) + "\n")
            else:
                expected = json.loads(stream.readline()) if action is None else action
                compare(expected[1], actual, f"episode {episode}, step {episode_steps}")

        env = None
        for episode in range(args.episodes):
            portal = not args.benchmark and episode % 3 != 0
            build = FIXED_BUILD if args.benchmark or episode % 3 != 2 else battle_build
            seed = (7_200_000 if args.benchmark and not args.full_config else 100_000) + episode
            rng = random.Random(seed)
            if args.full_config:
                from riftnet.ppo import PRIOR_BUILDS
                portal = True
                kwargs = dict(full_info=True, auto_preview=True, rift_choice=True, build_choice=True,
                              build=PRIOR_BUILDS["summoner"], prior_mix=0.5, start_spell="random",
                              forced_prob=0.3, forced_max=3)
                if args.step10:
                    kwargs.update(shop_anytime=True, shrines=True, bonus_practice=0.3, craft_choice=True)
            else:
                kwargs = dict(build=build, full_info=args.full_info and (not args.benchmark or not recording))
            if args.pin:
                kwargs["pin_unit_hashes"] = True
            if env is None or not args.eval:
                env = RiftEnv(max_steps=200, shaping=True, until_realm=None, auto_spend=True,
                              distance_maps=True, monster_info=True, portal_info=portal, **kwargs)
            try:
                episode_steps = 0
                if not args.benchmark and not args.eval:
                    ambient_rng = random.getstate()
                start = perf_counter()
                obs, info = env.reset(seed=seed)
                timing["total"] += perf_counter() - start
                if not args.benchmark and not args.eval:
                    assert random.getstate() == ambient_rng, "Reset changed caller RNG"
                if args.fixed_deadline or not args.eval and (not args.benchmark or args.full_config):
                    # The GUI frame deadline can move the death boundary by dozens of turns.
                    # Yield after each unit in both workers for a deterministic simulation check.
                    env.session.engine.Level.MAX_ADVANCE_TIME = -1
                check((obs, info, env.action_masks()))
                while True:
                    if recording:
                        slots = tuple(np.flatnonzero(info["action_mask"]).tolist())
                        action = (baseline._ppo_slot(obs, slots, rng) if args.checkpoint
                                  else explorer(env.session, slots, rng))
                        if not args.checkpoint and portal and ABORT_DEPLOY in slots and rng.random() < 0.15:
                            action = ABORT_DEPLOY
                        elif not args.checkpoint and portal and episode % 3 == 2 and rng.random() < 0.07:
                            action = rng.choice(slots)
                        expected = action
                    else:
                        expected = json.loads(stream.readline())
                        action = expected if args.benchmark and not args.full_config else expected[0]
                        if args.benchmark and not args.full_config:
                            # Warm the same engine caches as the recording policy, outside timing.
                            slots = tuple(np.flatnonzero(info["action_mask"]).tolist())
                            selected = explorer(env.session, slots, rng)
                            assert selected == action, (episode, episode_steps, selected, action)
                    game = env.session.game
                    phase = ("deploy" if game.deploying else "shop" if env.build_choice and env._shopping
                             else "rift" if env.rift_choice and env._choosing_rift else "combat")
                    stats[f"phase_{phase}"] += 1
                    if not args.benchmark and not args.eval:
                        ambient_rng = random.getstate()
                    start = perf_counter()
                    obs, reward, terminated, truncated, info = env.step(action)
                    elapsed = perf_counter() - start
                    timing["total"] += elapsed
                    timing["step_only"] += elapsed
                    if not args.benchmark and not args.eval:
                        assert random.getstate() == ambient_rng, (episode, episode_steps, "Step changed caller RNG")
                    episode_steps += 1
                    stats["steps"] += 1
                    kind = decode(action).kind
                    stats[kind] += 1
                    stats["realm_entries"] += kind == "deploy"
                    stats["portal_steps"] += portal
                    stats["aborts"] += action == ABORT_DEPLOY
                    stats["max_realm"] = max(stats["max_realm"], info["realm"])
                    stats["max_spells"] = max(stats["max_spells"], int(np.count_nonzero(obs["spell_ids"])))
                    if not args.eval or terminated or truncated:
                        check((obs, reward, terminated, truncated, info, env.action_masks()), expected)
                    if terminated or truncated:
                        break
            finally:
                if not args.eval or episode + 1 == args.episodes:
                    env.close()
        if not recording:
            assert not stream.read(), "Unconsumed baseline records"
    print(f"{args.episodes} episodes, {dict(stats)}", flush=True)
    if args.benchmark:
        print("Exclusive ms/step including amortized reset")
        for name, seconds in sorted(timing.items()):
            print(f"  {name:14s} {seconds * 1000 / stats['steps']:7.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path(r"D:\RiftNet\src"))
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--trace", type=Path, default=Path("artifacts/speed-compare.jsonl"))
    parser.add_argument("--full-config", action="store_true")
    parser.add_argument("--step10", action="store_true", help="include the step 9 and 10 options in --full-config")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--fixed-deadline", action="store_true")
    parser.add_argument("--pin", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--full-info", action="store_true", help="enable full info on the benchmark replay")
    parser.add_argument("--worker", choices=["record", "replay"])
    parser.add_argument("--source")
    args = parser.parse_args()
    if args.step10 and not args.full_config:
        parser.error("--step10 requires --full-config")
    if args.benchmark and args.full_config and args.worker != "replay":
        parser.error("full-config benchmarking replays an existing equivalence trace")
    if args.worker:
        worker(args)
        return
    optimized = Path(__file__).resolve().parents[1] / "src"
    for mode, source in [("record", args.original), ("replay", optimized)]:
        env = dict(os.environ, PYTHONPATH=str(source.resolve()), PYTHONHASHSEED="0")
        command = [sys.executable, __file__, *sys.argv[1:], "--worker", mode, "--source", str(source)]
        subprocess.run(command, env=env, check=True)
    print("Both runs completed" if args.benchmark else "0 mismatches")


if __name__ == "__main__":
    main()

