"""Actor processes: one RiftEnv each, exchanging observations with the trainer through shared memory.

Kept free of torch so spawned actors do not load it (about 0.8 GB of commit per actor).
"""

import math
from multiprocessing.shared_memory import SharedMemory
import sys
import traceback

import numpy as np

from .adapter import CRAFT_METRICS, CAST_OFFSET, EQUIPMENT_OFFSET, DEPLOY_OFFSET, SHOP_DONE, SHOP_OFFSET, REROLL_METRICS, TILES, UPGRADE_OFFSET, cast_opportunities
from .env import SHOP_COUNTS, RiftEnv

MAX_ENGINE_ERRORS = 20  # per actor process; more than this means something systematic, so fail loudly


class _ObservationSlot:
    """Shared arrays owned by the trainer and opened by one actor."""

    def __init__(self, space, action_count: int, name: str | None = None):
        # Put the widest dtypes first so each array starts at an aligned offset.
        fields = sorted(((key, field) for key, field in space.spaces.items() if key != "rift_previews"),
                        key=lambda item: -item[1].dtype.itemsize)
        sizes = [(key, field.shape, field.dtype, math.prod(field.shape) * field.dtype.itemsize)
                 for key, field in fields]
        stride = sum(size for _, _, _, size in sizes)
        alignment = sizes[0][2].itemsize
        stride = (stride + alignment - 1) // alignment * alignment
        action_count = int(action_count)
        self.memory = SharedMemory(name=name, create=name is None, size=2 * stride + action_count)
        self.observation, self.final_obs = {}, {}
        for arrays, offset in ((self.observation, 0), (self.final_obs, stride)):
            for key, shape, dtype, size in sizes:
                arrays[key] = np.ndarray(shape, dtype, buffer=self.memory.buf, offset=offset)
                offset += size
        self.mask = np.ndarray(action_count, np.bool_, buffer=self.memory.buf, offset=2 * stride)

    @staticmethod
    def write(destination: dict, observation: dict):
        for key, target in destination.items():
            np.copyto(target, observation[key], casting="no")

    def close(self, *, unlink=False):
        self.observation.clear()
        self.final_obs.clear()
        self.mask = None
        self.memory.close()
        if unlink:
            self.memory.unlink()


def _actor(conn, game_dir: str | None, env_kwargs: dict, seed: int, slot_name: str, long_value: bool = False,
           start_weights_name: str | None = None, controls: dict | None = None) -> None:
    """Publish each observation before sending its result, then wait for the action.

    ``controls`` maps "curriculum_weights" / "ban_probs" to shared float64 arrays the trainer rewrites;
    each reset reads their current values.
    """
    env = slot = weights_memory = None
    control_memories = []
    try:
        env = RiftEnv(game_dir, **env_kwargs)
        slot = _ObservationSlot(env.observation_space, env.action_space.n, slot_name)
        if start_weights_name is not None:
            # The trainer rewrites these start-spell weights; each reset reads the current values.
            weights_memory = SharedMemory(name=start_weights_name)
            env.start_weights = np.ndarray(len(env.start_pool), np.float64, buffer=weights_memory.buf)
        for key, (name, size) in (controls or {}).items():
            memory = SharedMemory(name=name)
            control_memories.append(memory)
            view = np.ndarray(size, np.float64, buffer=memory.buf)
            if key == "curriculum_weights":
                env._curriculum.weights = view
            elif key == "ban_probs":
                env.ban_probs = view
            elif key == "id_dropout_p":
                env.id_dropout_p = view
            else:
                raise ValueError(f"Unknown control channel: {key}")
        reseed = np.random.default_rng(seed)
        observation, info = env.reset(seed=seed)
        length, result, engine_errors = 0, None, 0
        practice_usage = np.zeros((2, 2), dtype=np.int64)  # all/bonus, opportunities/casts
        hidden_stats = (np.zeros(6, dtype=np.int64)
                        if env.desc_tags and (env.id_dropout > 0 or env.id_dropout_p is not None) else None)
        pending_craft_hidden = None
        curriculum = env._curriculum
        while True:
            slot.write(slot.observation, observation)
            np.copyto(slot.mask, info["action_mask"])
            previews = observation.get("rift_previews")
            conn.send(("previews", result, previews) if previews else result)
            action = conn.recv()
            if action is None:
                break
            affordable = env.shop_anytime and bool(info["action_mask"][SHOP_OFFSET:SHOP_DONE].any())
            if env.bonus_practice and not (curriculum is not None and curriculum.is_practice):
                spells = env.session.game.p1.spells
                bonus = {buy["name"] for buy in env.bonus_buys if buy["kind"] == "buy_spell"}
                opportunities = cast_opportunities(info["action_mask"])
                practice_usage[0, 0] += len(opportunities)
                practice_usage[1, 0] += sum(spells[i].name in bonus for i in opportunities)
                if CAST_OFFSET <= action < DEPLOY_OFFSET:
                    practice_usage[0, 1] += 1
                    practice_usage[1, 1] += spells[(action - CAST_OFFSET) // TILES].name in bonus
            previous_crafts = info.get("equipment_crafted", 0)
            if hidden_stats is not None:
                spell_hidden = observation["spell_id_hidden"]
                for idx in cast_opportunities(info["action_mask"]):
                    hidden_stats[2 if spell_hidden[idx] else 4] += 1
                if CAST_OFFSET <= action < DEPLOY_OFFSET:
                    hidden_stats[3 if spell_hidden[(action - CAST_OFFSET) // TILES] else 5] += 1
                if SHOP_OFFSET <= action < UPGRADE_OFFSET:
                    hidden_stats[0 if observation["shop_id_hidden"][action - SHOP_OFFSET] else 1] += 1
                elif EQUIPMENT_OFFSET <= action < SHOP_DONE:
                    is_hidden = bool(observation["shop_id_hidden"][action - SHOP_OFFSET])
                    if env.craft_choice:
                        pending_craft_hidden = is_hidden
                    else:
                        hidden_stats[0 if is_hidden else 1] += 1
            try:
                observation, reward, terminated, truncated, info = env.step(action)
            except Exception:
                # A bug inside the game engine (e.g. a vanilla spell dereferencing a unit that died mid-cast)
                # must not take the whole training run down. End the episode as a truncation from the last
                # good observation and start a fresh game; give up only if it keeps happening.
                engine_errors += 1
                print(f"[actor {seed}] engine error {engine_errors}/{MAX_ENGINE_ERRORS}, episode truncated:\n"
                      f"{traceback.format_exc()}", file=sys.stderr, flush=True)
                if engine_errors > MAX_ENGINE_ERRORS:
                    raise
                reward, terminated, truncated = 0.0, False, True
                info = {**info, "outcome": "engine_error", "cast": False, "cast_on_enemy": False,
                        "base_reward": 0.0, "equipment_crafted": previous_crafts}
            length += 1
            result = {"reward": float(reward), "done": terminated or truncated,
                      "terminated": terminated, "truncated": truncated,
                      "cast": info["cast"], "cast_on_enemy": info["cast_on_enemy"]}
            if curriculum is not None:
                if curriculum.is_practice:
                    result["curriculum_practice"] = True
                    result["curriculum_realm"] = curriculum.start_realm
                if curriculum.capture_stats is not None:
                    result["curriculum_capture"] = curriculum.capture_stats
                    curriculum.capture_stats = None
            if env.shop_anytime:
                result["affordable"] = affordable
                result["purchase"] = SHOP_OFFSET <= action < SHOP_DONE
                if env.craft_choice:
                    result["purchase"] = (SHOP_OFFSET <= action < EQUIPMENT_OFFSET
                                          or info["equipment_crafted"] > previous_crafts)
            if hidden_stats is not None and pending_craft_hidden is not None:
                if info.get("equipment_crafted", 0) > previous_crafts:
                    hidden_stats[0 if pending_craft_hidden else 1] += 1
                    pending_craft_hidden = None
                elif not env.craft_choice or getattr(env.session.game, "_riftnet_craft", None) is None:
                    pending_craft_hidden = None
            if long_value:
                result["base_reward"] = info["base_reward"]
            if "shop_off_prior" in info:
                result["shop_off_prior"] = info["shop_off_prior"]
            if result["done"]:
                result.update(outcome=info["outcome"], realm=info["realm"],
                              level_cleared=info["level_cleared"], length=length,
                              start_spell=env.session.starting_spell, had_forced_buys=bool(env.forced_buys))
                result.update({key: info[key] for key in (*SHOP_COUNTS, *CRAFT_METRICS, *REROLL_METRICS, "rift_choices", "shrine_visits", "shrine_purchases") if key in info})
                if curriculum is not None:
                    result["curriculum_visits"] = dict(curriculum.visits)
                if env.spell_bans:
                    result.update(bought_spells=list(env._spell_purchases), banned_spells=list(env._banned_names),
                                  ban_active=bool(env._banned))
                if env.pickup_reward:
                    result["pickups"] = dict(env._pickups)
                if env._exam_usage is not None:
                    result["exam_item"] = env._exam_usage.finish()
                if env.build_choice and env.prior_mix:
                    result["prior_weight"] = env.prior_weight
                if env.bonus_practice:
                    result.update(practice_episode=info["practice_episode"], practice_usage=practice_usage.tolist(),
                                  bonus_spells=sum(buy["kind"] == "buy_spell" for buy in env.bonus_buys),
                                  bonus_upgrades=sum(buy["kind"] == "buy_upgrade" for buy in env.bonus_buys))
                    practice_usage.fill(0)
                if hidden_stats is not None:
                    result["hidden_metrics"] = hidden_stats.tolist()
                    hidden_stats.fill(0)
                    pending_craft_hidden = None
                if not terminated:
                    slot.write(slot.final_obs, observation)
                length = 0
                observation, info = env.reset(seed=int(reseed.integers(2**31)))
                if curriculum is not None and curriculum.restore_seconds is not None:
                    result["curriculum_restore_seconds"] = curriculum.restore_seconds
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        pass
    except Exception:
        try:
            conn.send(("error", traceback.format_exc()))
        except OSError:
            pass
    finally:
        conn.close()
        if slot is not None:
            slot.close()
        if env is not None:
            env.start_weights = None
            env.ban_probs = None
            env.id_dropout_p = None
            if env._curriculum is not None:
                env._curriculum.weights = None
            env.close()
        if weights_memory is not None:
            weights_memory.close()
        for memory in control_memories:
            memory.close()
