"""Hash every observation, mask, reward and flag of seeded random play, for before/after comparison.

Run it once per source tree (PYTHONPATH selects the tree) and compare the printed digests:

    $env:PYTHONPATH = 'D:\\RiftNet\\src'; python tools/equivalence_check.py
    $env:PYTHONPATH = 'D:\\RiftNet-work\\step14\\src'; python tools/equivalence_check.py

With every step 14 flag off the two trees must print identical lines (profiles "board" and "training"). The
"curriculum" profile has no counterpart in older trees: run it twice on one tree and compare those two lines.
"""

import argparse
from hashlib import blake2b
import json
import os
import random
import sys

import numpy as np

from riftnet.env import RiftEnv

PROFILES = {
    "board": dict(until_realm=None, shaping=True, distance_maps=True),
    "training": dict(until_realm=None, shaping=True, distance_maps=True, monster_info=True, portal_info=True,
                     auto_preview=True, rift_choice=True, build_choice=True, full_info=True, shop_anytime=True,
                     shrines=True, craft_choice=True, forced_prob=0.3, forced_max=3, bonus_practice=0.3,
                     start_spell="random", prior_mix=0.5),
    # Resuming from saved realm entries draws from the game's snapshots, so this profile is only comparable with
    # itself: run it twice on one tree (the earlier "boss" profile was removed with boss practice).
    "curriculum": dict(until_realm=None, shaping=True, distance_maps=True, monster_info=True, portal_info=True,
                       auto_preview=True, rift_choice=True, build_choice=True, full_info=True, shop_anytime=True,
                       shrines=True, craft_choice=True, bonus_practice=0.3, start_spell="random", curriculum=0.6),
}


DETAIL_FROM = int(os.environ.get("EQ_DETAIL_FROM", "1000000000"))


def feed(digest, value):
    if isinstance(value, dict):
        for key in sorted(value):
            digest.update(key.encode())
            feed(digest, value[key])
    elif isinstance(value, (tuple, list)):
        for item in value:
            feed(digest, item)
    elif isinstance(value, np.ndarray):
        digest.update(np.ascontiguousarray(value).tobytes())
    else:
        digest.update(repr(value).encode())


def run(profile, steps, seed, trace=None):
    env = RiftEnv(None, max_steps=200, pin_unit_hashes=True, **PROFILES[profile])
    rng = random.Random(seed)
    digest = blake2b(digest_size=16)
    episodes = realms = 0
    try:
        observation, info = env.reset(seed=seed)
        for step in range(steps):
            if trace is not None and step >= DETAIL_FROM:
                for key in sorted(observation):
                    part = blake2b(digest_size=4)
                    feed(part, observation[key])
                    trace.write(f"  obs {key} {part.hexdigest()}\n")
            feed(digest, observation)
            feed(digest, info["action_mask"])
            slots = np.flatnonzero(info["action_mask"])
            slot = int(slots[rng.randrange(len(slots))])
            observation, reward, terminated, truncated, info = env.step(slot)
            feed(digest, (slot, reward, terminated, truncated))
            if trace is not None and step >= DETAIL_FROM:
                for key, value in sorted(info.items()):
                    if key != "action_mask":
                        trace.write(f"  info {key} {value!r}\n")
            # The engine itself reports a varying turn number at the end of some episodes (seen on the
            # unmodified code), so the turn is hashed only while the episode continues.
            skip = {"action_mask", "turn"} if terminated or truncated else {"action_mask"}
            feed(digest, {key: value for key, value in info.items() if key not in skip})
            realms = max(realms, info["realm"])
            if trace is not None:
                trace.write(f"{step} {digest.hexdigest()[:8]} {info['realm']} {int(terminated or truncated)}\n")
            if terminated or truncated:
                episodes += 1
                observation, info = env.reset(seed=seed + episodes)
    finally:
        env.close()
    return {"profile": profile, "steps": steps, "episodes": episodes, "max_realm": realms, "digest": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--profile", action="append", choices=sorted(PROFILES))
    parser.add_argument("--trace", help="write a per-step digest log to this file (one profile)")
    args = parser.parse_args()
    os.environ.setdefault("PYTHONHASHSEED", "0")
    for profile in args.profile or sorted(PROFILES):
        trace = open(args.trace, "w") if args.trace else None
        print(json.dumps(run(profile, args.steps, args.seed, trace)), flush=True)
        if trace:
            trace.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
