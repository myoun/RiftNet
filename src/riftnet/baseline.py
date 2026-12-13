"""Evaluate fixed policies on a shared panel of evaluation seeds."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import blake2b
import math
import multiprocessing
import os
from pathlib import Path
import random
import statistics
import time

import numpy as np

from .adapter import (CRAFT_METRICS, CRAFT_OFFSET, AUTOMATIC_SHRINES, EQUIPMENT_OFFSET, REROLL_METRICS, REROLL_RIFTS,
                      RIFT_OFFSET, SHOP_DONE, SHOP_OFFSET, SHRINE_OFFSET, UPGRADE_OFFSET, HeadlessSession,
                      action_count, action_slot, cast_opportunities, decode, shop_item, shop_items, shrine_options,
                      starting_spell_pool)
from .env import SHOP_COUNTS
from .install import Installation
from .policies import explorer
from .replay import _heuristic


POLICIES = ("random", "random_kind", "heuristic", "explorer", "ppo")
OUTCOMES = ("clear", "victory", "death", "step_limit")
_POLICY_SALT = 0x5EED_BA5E

_env = None
_comparison_env = None
_model = None


def _init_worker(game_dir: str, max_steps: int, checkpoint: str | None = None,
                 until_realm: int | None = 2, build: tuple[str, ...] | None = None,
                 compare_policies: bool = False, prior_weight: float | None = None,
                 forced_prob: float = 0.0, forced_max: int = 3,
                 shop_anytime: bool = False, shrines: bool = False, bonus_practice: float = 0.0,
                 craft_choice: bool = False, *, pin_unit_hashes=False, model_overrides=None,
                 hide_ids: bool = False, seed_mode: bool = False) -> None:
    global _env, _comparison_env, _model
    from .env import RiftEnv

    _model = _comparison_env = None
    if checkpoint:
        import torch
        from .ppo import build as build_model, load, load_into

        torch.set_num_threads(1)
        _model = load(Path(checkpoint))
        overrides = {key: True for key, enabled in (("shop_anytime", shop_anytime), ("shrines", shrines),
                                                    ("craft_choice", craft_choice)) if enabled}
        overrides.update(model_overrides or {})
        if any(getattr(_model, key) != value for key, value in overrides.items()):
            original = torch.load(checkpoint, map_location="cpu", weights_only=True)
            torch.manual_seed(0)
            _model = build_model({**original["config"], **overrides}).eval()
            load_into(_model, original["model"])
        shop_anytime, shrines, craft_choice = _model.shop_anytime, _model.shrines, _model.craft_choice
    options = dict(max_steps=max_steps, until_realm=until_realm, auto_spend=until_realm is None,
                   full_info=_model is not None and _model.full_info,
                   distance_maps=_model is not None and _model.distance,
                   monster_info=_model is not None and _model.monster_info,
                   portal_info=_model is not None and _model.portal_info,
                   auto_preview=_model is not None and _model.auto_preview,
                   shop_anytime=shop_anytime, shrines=shrines, bonus_practice=bonus_practice,
                   evaluation_metrics=True, craft_choice=craft_choice, pin_unit_hashes=pin_unit_hashes,
                   seed_mode=seed_mode)
    if build:
        options["build"] = build
    elif _model is not None and _model.build_choice:
        from .ppo import PRIOR_BUILDS
        options["build"] = PRIOR_BUILDS[getattr(_model, "prior_build", "fixed")]
    rift_choice = _model is not None and _model.rift_choice
    build_choice = craft_choice or (_model is not None and _model.build_choice)
    if _model is not None and build_choice:
        options["prior_rule"] = _model.prior_rule
    desc_tags = _model is not None and getattr(_model, "desc_tags", False)
    effective_prior_weight = prior_weight
    if effective_prior_weight is None and _model is not None and _model.observe_prior_weight:
        effective_prior_weight = 0.0
    _env = RiftEnv(game_dir, rift_choice=rift_choice, build_choice=build_choice,
                   rift_reroll=_model is not None and _model.rift_reroll,
                   prior_mix=_model.prior_mix if _model is not None and build_choice else 0.0,
                   prior_weight=effective_prior_weight,
                   forced_prob=forced_prob, forced_max=forced_max,
                   desc_tags=desc_tags, id_dropout=1.0 if (hide_ids and desc_tags) else 0.0,
                   **options)
    if compare_policies and (rift_choice or build_choice) and not (forced_prob or shop_anytime or craft_choice):
        _comparison_env = RiftEnv(game_dir, **options)


def _ppo_slot(observation: dict, slots: tuple[int, ...], rng: random.Random, *, greedy=False) -> int:
    import torch

    with torch.inference_mode() if greedy else torch.no_grad():
        inputs = {key: torch.as_tensor(observation[key][None]) for key in _model.obs_keys}
        previews = [(0, preview) for preview in observation.get("rift_previews", ())]
        mask = None
        if _model.shop_anytime or _model.shrines:
            mask = torch.zeros((1, action_count(portal_info=_model.portal_info, rift_choice=_model.rift_choice,
                                               build_choice=_model.build_choice, shop_anytime=_model.shop_anytime,
                                               rift_reroll=_model.rift_reroll,
                                               shrines=_model.shrines, craft_choice=_model.craft_choice)), dtype=torch.bool)
            mask[0, list(slots)] = True
        logits, _ = _model(inputs, preview_delta=_model.preview_scores(inputs, previews), mask=mask)
    legal = logits[0].double().numpy()[list(slots)]
    if greedy:
        return slots[int(legal.argmax())]
    weights = np.exp(legal - legal.max())
    cumulative = np.cumsum(weights / weights.sum())
    return slots[min(int(np.searchsorted(cumulative, rng.random(), side="right")), len(slots) - 1)]


def _choose(policy: str, slots: tuple[int, ...], rng: random.Random, observation: dict, session, *, chosen_rift=None) -> int:
    if policy == "ppo":
        return _ppo_slot(observation, slots, rng)
    if policy == "random":
        return rng.choice(slots)
    if policy == "random_kind":
        # What a policy that picks the action kind first, then its target, does at initialization.
        by_kind = {}
        for slot in slots:
            by_kind.setdefault(decode(slot).kind, []).append(slot)
        return rng.choice(by_kind[rng.choice(sorted(by_kind))])
    if REROLL_RIFTS in slots:
        if len(slots) == 1:
            return REROLL_RIFTS
        slots = tuple(slot for slot in slots if slot != REROLL_RIFTS)
    if slots[0] >= CRAFT_OFFSET:
        preferred = observation["craft_prior"].nonzero()[0]
        return CRAFT_OFFSET + int(preferred[0]) if len(preferred) else slots[0]
    if slots[0] >= SHRINE_OFFSET:
        return next((slot for slot in slots if decode(slot).kind == "shrine_pick"), slots[0])
    if slots[0] < SHOP_OFFSET and slots[-1] >= SHOP_OFFSET:
        if session.game.cur_level.cur_shop is None and "shop_items" in observation:
            purchase = next((slot for slot in slots if SHOP_OFFSET <= slot < SHOP_DONE
                             and observation["shop_items"][slot - SHOP_OFFSET, -1] > 0), None)
            if purchase is not None:
                return purchase
        slots = tuple(slot for slot in slots if slot < SHOP_OFFSET)
    if slots[0] >= SHOP_OFFSET:
        return max(slots, key=lambda slot: observation["shop_items"][slot - SHOP_OFFSET, -1])
    if slots[0] >= RIFT_OFFSET:
        return rng.choice(slots)
    if policy == "explorer":
        return explorer(session, slots, rng, chosen_rift=chosen_rift)
    return action_slot(_heuristic(session, slots, rng))


PICKUP_KINDS = ("memory_orb", "component", "ruby_heart", "other")
ITEM_KINDS = PICKUP_KINDS[:3]  # floor items; "other" is the automatic shrines


class _RealmPickups:
    def __init__(self, level, Level):
        self.level = level
        self.types = (Level.MemoryOrb, Level.ComponentPickup, Level.HeartDot)
        self.present = {}
        self.collected = set()
        self.scan()
        level.event_manager.register_global_trigger(Level.EventOnItemPickup, self.on_pickup)

    def kind(self, prop):
        return next((kind for kind, cls in zip(PICKUP_KINDS, self.types) if isinstance(prop, cls)), "other")

    def scan(self):
        for prop in self.level.props:
            if isinstance(prop, self.types) or type(prop).__name__ in AUTOMATIC_SHRINES:
                self.present[prop] = self.kind(prop)

    def on_pickup(self, event):
        if event.item.level is self.level:
            self.present[event.item] = self.kind(event.item)
            self.collected.add(event.item)


class _ShopLog:
    def __init__(self):
        self.game = None
        self.rows = []
        self._affordable = None
        self._signature = None
        self._craft = None

    def _offers(self, mask=None):
        game = self.game
        if game.cur_level.cur_shop is not None:
            return None, None
        player = game.p1
        signature = (player.xp, tuple(player.spells), tuple(player.buffs), len(game.all_player_spells),
                     game.deploying, mask is None)
        if signature == self._signature:
            return self._affordable
        offers = [None, None]
        for slot, item in shop_items(game):
            if slot >= EQUIPMENT_OFFSET:
                break
            if not (game.can_shop(item) if mask is None else mask[slot]):
                continue
            index = int(slot >= UPGRADE_OFFSET)
            cost = game.get_upgrade_cost(item)
            if offers[index] is None or cost > offers[index]["cost"]:
                offers[index] = {"name": item.name, "cost": cost}
                if index:
                    offers[index]["spell"] = item.prereq.name
        self._affordable = tuple(offers)
        self._signature = signature
        return self._affordable

    def _record(self, source, kind, item=None, *, mask=None):
        game, player = self.game, self.game.p1
        spell, upgrade = self._offers(mask)
        if source == "fixed" and kind == "done" and spell is None and upgrade is None:
            return None
        cost = game.get_upgrade_cost(item) if kind in ("buy_spell", "buy_upgrade") else 0
        row = {"realm": game.level_num, "turn": game.cur_level.turn_no, "source": source,
               "sp_available": player.xp, "most_expensive_spell": spell, "most_expensive_upgrade": upgrade,
               "chosen": {"kind": kind, "name": getattr(item, "name", None), "cost": cost}}
        if kind == "buy_upgrade":
            row["chosen"]["spell"] = item.prereq.name
        self.rows.append(row)

        def finish():
            row["sp_left"] = player.xp
            row["sp_spent"] = cost if source != "bonus" and kind in ("buy_spell", "buy_upgrade") else 0

        return finish

    def fixed(self, kind, item):
        return self._record("fixed", kind, item)

    def automatic(self, source, action):
        return self._record(source, action.kind, shop_item(self.game, action))

    def policy(self, action, mask):
        game = self.game
        kind = action.kind
        if kind in ("buy_spell", "buy_upgrade"):
            return self._record("policy", kind, shop_item(game, action), mask=mask)
        if kind == "craft":
            finish = self._record("policy", kind, shop_item(game, action), mask=mask)
            self._craft = self.rows[-1]
            self._craft["craft_outcome"] = "pending"

            def finish_craft():
                finish()
                self._finish_craft("completed")

            return finish_craft
        if self._craft and kind in ("craft_cancel", "component_pick"):
            return lambda: self._finish_craft("cancelled" if kind == "craft_cancel" else "completed")
        if game.cur_level.cur_shop is not None and kind.startswith("shrine_"):
            item = shrine_options(game)[0][action.x] if kind == "shrine_pick" else None
            leaving = kind == "shrine_back" and getattr(game.cur_level.cur_shop, "stage", 1) <= 1
            return self._record("shrine", "done" if leaving else kind, item, mask=mask)
        if kind == "shop_done" or mask[SHOP_OFFSET:SHOP_DONE].any():
            return self._record("policy", "done", mask=mask)
        return None

    def _finish_craft(self, outcome):
        if self._craft and getattr(self.game, "_riftnet_craft", None) is None:
            self._craft["craft_outcome"] = outcome
            self._craft = None


def run_episode(policy: str, seed: int | str, start_spell: str | None = None) -> dict:
    """Play one episode in this worker's environment and summarize it."""
    env = _comparison_env if policy != "ppo" and _comparison_env is not None else _env
    shop = _ShopLog()
    env._evaluation_purchase = shop
    try:
        return _play_episode(env, shop, policy, seed, start_spell)
    finally:
        env._evaluation_purchase = None


def _play_episode(env, shop, policy, seed, start_spell):
    seed_code = None
    if isinstance(seed, str):
        from .adapter import _load_engine
        from .seed_mode import load_seed_mode

        with env.session.scope():
            _load_engine(env.session.installation)
            seed_code = load_seed_mode().canonical_seed(seed)
        seed = int.from_bytes(blake2b(seed_code.encode("ascii"), digest_size=8).digest(), "big")
    rng = random.Random(seed ^ _POLICY_SALT)
    start = time.perf_counter()
    env.start_spell = start_spell
    if seed_code is None:
        observation, info = env.reset(seed=seed)
    else:
        observation, info = env.reset(seed=seed, options={"seed_mode": seed_code})
    row = {"policy": policy, "seed": seed_code if seed_code is not None else seed,
           "floor_clear_step": None, "floor_clear_turn": None,
           "hp_at_floor_clear": None}
    kinds = Counter()
    steps = casts = hits = 0
    total = 0.0
    realm_steps = {}
    game, Level = env.session.game, env.session.engine.Level
    player = game.p1
    own = set()
    opportunities, casts_by_spell = Counter(), Counter()
    pickup_present, pickup_collected = Counter(), Counter()
    pickup = _RealmPickups(game.cur_level, Level)
    realms = [_realm_record(game, player)]
    rift_options = []
    logged_reroll_realms = set()
    affordable_decisions = 0
    max_components = 0
    sp_samples = sp_sum = 0

    def source(name):
        if name == env.session.starting_spell:
            return "start", name
        if name in env.forced_buys:
            return "forced", name
        if any(buy["kind"] == "buy_spell" and buy["name"] == name for buy in env.bonus_buys):
            return "bonus", name
        if name in own or name in env.auto_buys:
            return "own_purchase", name
        return "other", name  # shrine or equipment acquisition

    def finish_realm(sp_exit, budget, *, count_pickups=True):
        pickup.scan()
        if count_pickups:
            pickup_present.update(pickup.present.values())
            pickup_collected.update(pickup.present[prop] for prop in pickup.collected)
        orbs = {prop for prop, kind in pickup.present.items() if kind == "memory_orb"}
        collected = len(orbs & pickup.collected)
        left = len(orbs) - collected
        items = [(prop, kind) for prop, kind in pickup.present.items() if kind in ITEM_KINDS]
        realms[-1].update(sp_exit=sp_exit, memory_orbs_present=len(orbs), memory_orbs_collected=collected,
                          memory_orbs_left=left, steps_remaining_at_exit=budget,
                          enemies_alive_at_exit=pickup.level.has_enemy_units(),
                          items_present=dict(Counter(kind for _, kind in items)),
                          items_left=dict(Counter(kind for prop, kind in items if prop not in pickup.collected)))
        _close_realm(realms[-1])

    while True:
        mask = info["action_mask"]
        slots = tuple(map(int, np.flatnonzero(mask)))
        sp_before = player.xp
        sp_sum += sp_before
        sp_samples += 1
        affordable_decisions += bool(mask[SHOP_OFFSET:SHOP_DONE].any())
        if env.rift_reroll and mask[REROLL_RIFTS] and game.level_num not in logged_reroll_realms:
            rift_options.append({"stage": "available", **_rift_options(game, Level)})
            logged_reroll_realms.add(game.level_num)
        slot = _choose(policy, slots, rng, observation, env.session,
                       chosen_rift=env._chosen_rift if env.rift_choice else None)
        action = decode(slot)
        finish_shop = shop.policy(action, mask)
        kinds[action.kind] += 1
        for index in cast_opportunities(mask):
            opportunities[source(player.spells[index].name)] += 1
        if action.kind == "cast":
            casts_by_spell[source(player.spells[action.spell].name)] += 1
        if action.kind == "buy_spell":
            own.add(shop_item(game, action).name)
        if action.kind == "choose_rift":
            rift_options.append(_rift_options(game, Level, (action.x, action.y)))
        elif action.kind == "reroll_rifts":
            reroll = {"stage": "reroll", **_rift_options(game, Level)}
        realm = game.level_num
        budget_before = max(0, env.max_steps - env._realm_steps)
        arriving = _RealmPickups(game.next_level, Level) if action.kind == "deploy" else None
        observation, _, terminated, truncated, info = env.step(slot)
        if finish_shop:
            finish_shop()
        if action.kind == "reroll_rifts":
            reroll["after_options"] = _rift_options(game, Level)["options"]
            rift_options.append(reroll)
        if env.craft_choice:
            max_components = max(max_components, len(player.components))
        total += info["base_reward"]
        realm_steps[realm] = realm_steps.get(realm, 0) + 1
        casts += info["cast"]
        hits += info["cast_on_enemy"]
        steps += 1
        # The rift opens on clear, so the clear is always observed before the move into realm 2.
        if row["floor_clear_step"] is None and info["level_cleared"] and info["realm"] == 1:
            row.update(floor_clear_step=steps, floor_clear_turn=info["turn"],
                       hp_at_floor_clear=round(max(0, player.cur_hp) / player.max_hp, 4))
        if game.cur_level is not pickup.level:
            finish_realm(sp_before, budget_before)
            pickup = arriving or _RealmPickups(game.cur_level, Level)
            realms.append(_realm_record(game, player))
        pickup.scan()
        if terminated or truncated:
            finish_realm(player.xp, max(0, env.max_steps - env._realm_steps),
                         count_pickups=info["level_cleared"] or info["outcome"] == "victory")
            break
    if env.rift_choice or env.build_choice:
        row.update(rift_choice=env.rift_choice, build_choice=env.build_choice)
    if env.rift_reroll:
        row.update(rift_reroll=True, **{key: info[key] for key in REROLL_METRICS})
    row["realms"] = realms
    row["rift_options"] = rift_options
    row.update(shop_moments=shop.rows, sp_held_sum=sp_sum, sp_held_samples=sp_samples)
    return {**row, "start_spell": env.session.starting_spell, "forced_buys": list(env.forced_buys),
            "outcome": info["outcome"], "return": total, "steps": steps, "realm": info["realm"],
            "realm_steps": realm_steps, "sp_unspent": info["sp"], "max_hp": player.max_hp,
            "upgrades": sorted(buff.name for buff in player.buffs if getattr(buff, "prereq", None)),
            "death_cause": _death_cause(game) if info["outcome"] == "death" else None,
            "actions": dict(kinds), "casts": casts, "casts_on_enemy": hits,
            "seconds": time.perf_counter() - start,
            "affordable_decisions": affordable_decisions,
            **{key: info[key] for key in (*SHOP_COUNTS, "shrine_visits", "shrine_purchases")},
            **({**{key: info[key] for key in CRAFT_METRICS}, "max_components_held": max_components}
               if env.craft_choice else {}),
            "pickup_present": dict(pickup_present), "pickup_collected": dict(pickup_collected),
            "practice_episode": info.get("practice_episode", False), "bonus_buys": env.bonus_buys,
            "spell_cast_usage": [{"source": source, "spell": name, "opportunities": count,
                                  "casts": casts_by_spell[source, name]}
                                 for (source, name), count in sorted(opportunities.items())]}


def _realm_record(game, player) -> dict:
    """What the level generator put in the realm just entered, read without touching any RNG."""
    gen = getattr(game.cur_level, "gen_params", None)
    bosses = list(getattr(gen, "bosses", None) or [])
    return {"realm": game.level_num,
            "monster_lvl": getattr(gen, "monster_lvl", None),
            "base_monster_lvl": getattr(gen, "base_monster_lvl", None),
            "bosses": [unit.name for unit in bosses],
            "hp": player.cur_hp, "max_hp": player.max_hp,
            "sp_entry": player.xp,
            "spells": len(player.spells),
            "upgrades": sum(1 for buff in player.buffs if getattr(buff, "prereq", None)),
            "_boss_units": bosses}


def _rift_options(game, Level, chosen=None) -> dict:
    """The rifts on offer with already-generated destinations."""
    options = []
    for prop in game.cur_level.props:
        if not isinstance(prop, Level.Portal) or prop.locked or prop.next_level is None:
            continue
        level = prop.next_level
        gen = getattr(level, "gen_params", None)
        placed = {id(unit) for unit in level.units}
        options.append({"pos": [prop.x, prop.y], "chosen": (prop.x, prop.y) == chosen,
                        "monster_lvl": getattr(gen, "monster_lvl", None),
                        "base_monster_lvl": getattr(gen, "base_monster_lvl", None),
                        "bosses": [unit.name for unit in (getattr(gen, "bosses", None) or [])
                                   if id(unit) in placed]})
    return {"realm": game.level_num, "options": options}


def _close_realm(record: dict) -> dict:
    units = record.pop("_boss_units", [])
    record["bosses_alive"] = [unit.name for unit in units if unit.is_alive()]
    return record


def _death_cause(game) -> str | None:
    sources = game.cur_level.damage_taken_sources
    return str(max(sources, key=sources.get)) if sources else None


def _run_episode(item: tuple[str, int | str, str | None]) -> dict:
    return run_episode(*item)


def wilson(successes: int, total: int, z: float = 1.96) -> list[float]:
    """95% Wilson score interval for a binomial rate."""
    if not total:
        return [0.0, 0.0]
    rate = successes / total
    denominator = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def _distribution(values: list[int]) -> dict | None:
    if not values:
        return None
    ordered = sorted(values)
    return {"mean": round(statistics.fmean(ordered), 2), "median": statistics.median(ordered),
            "p90": ordered[min(len(ordered) - 1, math.ceil(0.9 * len(ordered)) - 1)],
            "min": ordered[0], "max": ordered[-1]}


def _rate(count: int, total: int) -> dict:
    return {"count": count, "rate": round(count / total, 4) if total else 0.0, "ci95": wilson(count, total)}


def _shop_summary(rows):
    spent, purchases, instead = Counter(), Counter(), Counter()
    orbs = dict.fromkeys(("present", "collected", "step_budget_exhausted",
                         "enemies_remained_with_steps", "no_enemies_with_steps"), 0)
    moments = opportunities = 0
    for row in rows:
        for realm in row["realms"]:
            orbs["present"] += realm["memory_orbs_present"]
            orbs["collected"] += realm["memory_orbs_collected"]
            if not realm["steps_remaining_at_exit"]:
                reason = "step_budget_exhausted"
            elif realm["enemies_alive_at_exit"]:
                reason = "enemies_remained_with_steps"
            else:
                reason = "no_enemies_with_steps"
            orbs[reason] += realm["memory_orbs_left"]
        for moment in row["shop_moments"]:
            choice = moment["chosen"]
            if moment["sp_spent"]:
                spent[choice["cost"]] += moment["sp_spent"]
                purchases[choice["cost"]] += 1
            if moment["source"] in ("policy", "fixed"):
                moments += 1
                offer = moment["most_expensive_spell"]
                if offer and offer["cost"] >= 4:
                    opportunities += 1
                    kind = choice["kind"]
                    if kind == "craft" and moment["craft_outcome"] != "completed":
                        kind = f"craft_{moment['craft_outcome']}"
                    instead[kind, choice["name"], choice["cost"]] += 1
    samples = sum(row["sp_held_samples"] for row in rows)
    return {"sp_spent_by_cost": dict(sorted(spent.items())),
            "sp_purchases_by_cost": dict(sorted(purchases.items())),
            "mean_sp_held": round(sum(row["sp_held_sum"] for row in rows) / samples, 4) if samples else None,
            "memory_orbs_all_realms": orbs,
            "shop_moments": moments, "spell_cost_4_plus_affordable": _rate(opportunities, moments),
            "choices_when_spell_cost_4_plus_affordable": [
                {"kind": kind, "name": name, "cost": cost, "count": count}
                for (kind, name, cost), count in sorted(instead.items(), key=lambda entry: (-entry[1], entry[0]))]}


def _items_left_summary(rows):
    """Floor items still on the floor when the agent left a realm (or died / ran out of steps in it).

    ``left_enemies_alive``: the realm still held enemies at exit. ``left_after_clear``: the realm was
    cleared of enemies and the items were left anyway.
    """
    table = {kind: dict.fromkeys(("present", "left", "left_enemies_alive", "left_after_clear"), 0)
             for kind in ITEM_KINDS}
    for row in rows:
        for realm in row["realms"]:
            present, left = realm.get("items_present", {}), realm.get("items_left", {})
            split = "left_enemies_alive" if realm.get("enemies_alive_at_exit") else "left_after_clear"
            for kind in ITEM_KINDS:
                table[kind]["present"] += present.get(kind, 0)
                table[kind]["left"] += left.get(kind, 0)
                table[kind][split] += left.get(kind, 0)
    return table


def summarize(rows: list[dict]) -> dict:
    total = len(rows)
    outcomes = Counter(row["outcome"] for row in rows)
    floor_cleared = [row for row in rows if row["floor_clear_step"] is not None]
    cleared = [row for row in rows if row["outcome"] == "clear"]
    seconds = sum(row["seconds"] for row in rows)
    steps = sum(row["steps"] for row in rows)
    actions = Counter()
    for row in rows:
        actions.update(row["actions"])
    by_start = {}
    for row in rows:
        if "start_spell" in row:
            by_start.setdefault(row["start_spell"], []).append(row["realm"])
    measurements = {}
    if rows and "shop_moments" in rows[0]:
        measurements.update(_shop_summary(rows))
    if rows and "pickup_present" in rows[0]:
        present, collected, opportunities, usage = Counter(), Counter(), Counter(), Counter()
        for row in rows:
            present.update(row["pickup_present"])
            collected.update(row["pickup_collected"])
            for spell in row["spell_cast_usage"]:
                key = spell["source"], spell["spell"]
                opportunities[key] += spell["opportunities"]
                usage[key] += spell["casts"]
        if "shop_moments" in rows[0]:
            measurements["items_left_at_exit"] = _items_left_summary(rows)
        measurements.update(pickup_rates={
            key: {"collected": collected[key], "present": present[key],
                  "rate": round(collected[key] / present[key], 4) if present[key] else None}
            for key in PICKUP_KINDS})
        measurements.update({f"{key}_per_game": round(statistics.fmean(row[key] for row in rows), 4)
                             for key in (*SHOP_COUNTS, "shrine_visits", "shrine_purchases")})
        if "rift_rerolls" in rows[0]:
            rolls, available, used = (sum(row[key] for row in rows) for key in REROLL_METRICS)
            measurements["rift_rerolls_per_episode"] = round(rolls / total, 4)
            measurements["reroll_use_rate_when_available"] = round(used / available, 4) if available else None
        if "component_picks" in rows[0]:
            from .env import craft_rates

            totals = {key: sum(row[key] for row in rows) for key in (*CRAFT_METRICS, "equipment_crafted")}
            measurements.update(craft_rates(totals))
            measurements["max_components_held"] = max(row["max_components_held"] for row in rows)
            measurements["craft_cancels_per_game"] = round(totals["craft_cancels"] / total, 4)
        purchases = sum(sum(row[key] for key in SHOP_COUNTS) for row in rows)
        affordable = sum(row["affordable_decisions"] for row in rows)
        measurements.update(purchases_per_game=round(purchases / total, 4),
                            purchase_rate_when_affordable=round(
                                (sum(actions[k] for k in ("buy_spell", "buy_upgrade")) +
                                 (sum(row["equipment_crafted"] for row in rows)
                                  if "component_picks" in rows[0] else actions["craft"])) / affordable, 4
                            ) if affordable else None,
                            affordable_decisions=affordable)
        measurements["spell_cast_usage"] = {
            source: {name: {"casts": usage[source, name], "opportunities": count,
                            "rate": round(usage[source, name] / count, 4)}
                     for (origin, name), count in sorted(opportunities.items()) if origin == source}
            for source in ("start", "own_purchase", "forced", "bonus", "other")
        }
        for active in (True, False):
            group = [row for row in rows if row["practice_episode"] == active]
            if group:
                label = "with" if active else "without"
                measurements[f"mean_realm_{label}_practice"] = round(statistics.fmean(row["realm"] for row in group), 2)
    return {
        **measurements,
        "episodes": total,
        **({"by_start_spell": {
                name: {"mean_realm": round(statistics.fmean(realms), 2), "max_realm": max(realms),
                       "final_realms": dict(sorted(Counter(realms).items()))}
                for name, realms in sorted(by_start.items())
            }, "overall_mean_realm": round(statistics.fmean(row["realm"] for row in rows), 2)}
           if by_start else {}),
        "floor_clear": _rate(len(floor_cleared), total),
        "outcomes": {outcome: _rate(outcomes[outcome], total) for outcome in OUTCOMES},
        "step_limit_after_floor_clear": _rate(sum(row["outcome"] == "step_limit" for row in floor_cleared), total),
        "mean_return": round(statistics.fmean(row["return"] for row in rows), 4),
        "steps_to_floor_clear": _distribution([row["floor_clear_step"] for row in floor_cleared]),
        "turns_to_floor_clear": _distribution([row["floor_clear_turn"] for row in floor_cleared]),
        "steps_to_realm_2": _distribution([row["steps"] for row in cleared]),
        "episode_steps": _distribution([row["steps"] for row in rows]),
        "hp_at_floor_clear": _distribution([row["hp_at_floor_clear"] for row in floor_cleared]),
        "actions": {kind: round(count / steps, 4) for kind, count in sorted(actions.items())},
        "cast_on_enemy": (round(sum(row["casts_on_enemy"] for row in rows) / casts, 4)
                          if (casts := sum(row["casts"] for row in rows)) else None),
        "steps_per_second_per_worker": round(steps / seconds, 1) if seconds else None,
        "realm_reached": _distribution([row["realm"] for row in rows]),
        "final_realms": dict(sorted(Counter(row["realm"] for row in rows).items())),
        "outcome_by_final_realm": {realm: dict(Counter(row["outcome"] for row in rows if row["realm"] == realm))
                                   for realm in sorted({row["realm"] for row in rows})},
        "death_causes": dict(Counter(row["death_cause"] for row in rows if row["death_cause"]).most_common(10)),
        "sp_unspent": _distribution([row["sp_unspent"] for row in rows]),
    }


def _paired(rows: list[dict], first: str, second: str) -> dict:
    """Counts of seeds where each policy reached realm 2, for a paired (McNemar) comparison."""
    by_seed = {}
    for row in rows:
        by_seed.setdefault((row["seed"], row.get("start_spell")), {})[row["policy"]] = row["realm"] >= 2
    pairs = Counter((result[first], result[second]) for result in by_seed.values())
    only_first, only_second = pairs[(True, False)], pairs[(False, True)]
    discordant = only_first + only_second
    # Exact two-sided binomial test on the discordant pairs.
    tail = sum(math.comb(discordant, k) for k in range(min(only_first, only_second) + 1)) / 2 ** discordant
    return {"both": pairs[(True, True)], f"only_{first}": only_first, f"only_{second}": only_second,
            "neither": pairs[(False, False)],
            "mcnemar_p": round(min(1.0, 2 * tail), 6) if discordant else 1.0}


def evaluate(installation: Installation, policies: tuple[str, ...], seed: int, count: int,
             max_steps: int, jobs: int, checkpoint: Path | None = None, until_realm: int | None = 2,
             build: tuple[str, ...] | None = None, prior_weight: float | None = None, *,
             start_spell: str | None = None, forced_prob: float = 0.0, forced_max: int = 3,
             shop_anytime: bool = False, shrines: bool = False, bonus_practice: float = 0.0,
                 craft_choice: bool = False, seed_mode_codes: tuple[str, ...] | None = None,
             pin_unit_hashes: bool = True, hide_ids: bool = False, seed_mode: bool = True) -> dict:
    """Run each policy once per seed. ``until_realm=None`` plays whole runs with the fixed SP rule,
    buying ``build`` (default ``adapter.FIXED_BUILD``) in order.

    Unit hashes are pinned to creation order by default (``pin_unit_hashes``): the engine iterates
    sets ordered by id()-based hashes, so otherwise two evaluations of one model on the same seeds
    differ. Training does not pin."""
    from .adapter import FIXED_BUILD
    from .env import validate_forced_options

    explicit = tuple(build) if build else None
    # Workers get only an explicit list: a build-choice checkpoint otherwise uses its own prior list.
    build = explicit or FIXED_BUILD
    for policy in policies:
        if policy not in POLICIES:
            raise ValueError(f"Unknown policy: {policy}")
    if ("ppo" in policies) != (checkpoint is not None):
        raise ValueError("The ppo policy and --checkpoint go together.")
    if prior_weight is not None and not 0 <= prior_weight <= 1:
        raise ValueError("prior_weight must be between 0 and 1")
    effective_prior_weight = prior_weight
    config = None
    if checkpoint is not None and (forced_prob or forced_max != 3 or effective_prior_weight is None):
        import torch

        config = torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]
    if effective_prior_weight is None and config is not None:
        if config.get("build_choice") and config.get("prior_mix", 0.0) > 0:
            effective_prior_weight = 0.0
    if forced_prob or forced_max != 3:
        build_choice = shop_anytime or craft_choice
        if config is not None:
            build_choice |= config.get("build_choice", False) or config.get("shop_anytime", False)
        validate_forced_options(build_choice, forced_prob, forced_max)
    if seed_mode_codes and not seed_mode:
        raise ValueError("seed_mode_codes cannot be combined with seed_mode=False.")
    use_seed_mode = bool(seed_mode_codes) or seed_mode
    if seed_mode_codes:
        seeds = tuple(dict.fromkeys(seed_mode_codes))
        if any(not code.strip() for code in seeds):
            raise ValueError("Provide a nonempty Seed Mode code for each baseline seed.")
    elif seed_mode:
        seeds = tuple(str(current) for current in range(seed, seed + count))
    else:
        seeds = range(seed, seed + count)
    starts = [start_spell]
    if start_spell == "all":
        def collect_starting_pool(game):
            starts[:] = starting_spell_pool(game)
            return None

        with HeadlessSession(installation) as session:
            if use_seed_mode:
                session.reset(seed, start_spell=collect_starting_pool, seed_mode=seeds[0])
            else:
                session.reset(seed, start_spell=collect_starting_pool)
    # Spawned workers read the hash seed at interpreter start.
    os.environ["PYTHONHASHSEED"] = "0"
    work = [(policy, current, spell) for policy in policies for spell in starts
            for current in seeds]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(jobs, len(work)), mp_context=multiprocessing.get_context("spawn"),
                             initializer=partial(_init_worker, pin_unit_hashes=pin_unit_hashes, hide_ids=hide_ids,
                                                 seed_mode=use_seed_mode),
                             initargs=(str(installation.path), max_steps,
                                       str(checkpoint) if checkpoint else None, until_realm, explicit,
                                       len(policies) > 1, effective_prior_weight, forced_prob, forced_max,
                                       shop_anytime, shrines, bonus_practice, craft_choice)) as pool:
        rows = list(pool.map(_run_episode, work, chunksize=1 if until_realm is None else 4))
    wall = time.perf_counter() - started
    phases = next(({key: row[key] for key in ("rift_choice", "build_choice")}
                   for row in rows if "rift_choice" in row), {})
    if any(row.get("rift_reroll") for row in rows):
        phases["rift_reroll"] = True
    uses_fixed_build = until_realm is None and any(not row.get("build_choice", False) for row in rows)
    report = {"build_id": installation.build_id, "fingerprint": installation.fingerprint,
              "seed_mode": use_seed_mode,
              **({"seed_mode_codes": list(dict.fromkeys(row["seed"] for row in rows))}
                 if use_seed_mode else {}),
              **({} if seed_mode_codes else {"start_seed": seed}),
              "count": len(seeds), "until_realm": until_realm, "max_steps_per_realm": max_steps,
              "hash_seed": 0, "pin_unit_hashes": pin_unit_hashes, "jobs": jobs,
              **({"build": list(build)} if uses_fixed_build else {}), **phases,
              **({"checkpoint": str(checkpoint)} if checkpoint else {}),
              **({"hide_ids": True} if hide_ids else {}),
              **({"prior_weight": effective_prior_weight} if effective_prior_weight is not None else {}),
              "wall_seconds": round(wall, 1),
              "steps_per_second": round(sum(row["steps"] for row in rows) / wall, 1),
              "policies": {policy: summarize([row for row in rows if row["policy"] == policy])
                           for policy in policies}}
    if len(policies) == 2:
        report["paired_realm_2"] = _paired(rows, *policies)
    report["episodes"] = [{key: value for key, value in row.items() if key != "seconds"} for row in rows]
    return report
