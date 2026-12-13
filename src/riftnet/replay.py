"""Record engine state and locate the first replay divergence."""

from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import random

from .adapter import (AUTOMATIC_SHRINES, CRAFT_CANCEL, CRAFT_OFFSET, DECISION_ACTIONS, EQUIPMENT_OFFSET, SHRINE_OFFSET, PASS_SLOT, REROLL_RIFTS, RIFT_OFFSET, SHOP_DONE, SHOP_OFFSET, UPGRADE_OFFSET, Action, Engine, HeadlessSession,
                      IllegalAction, _load_engine, bind_rift, close_shop, decode, equipment_craft_state, open_rifts, preview_open_rifts, preserve_shop_slots, random_starting_spell, shrine_options, spend_sp)
from .install import Installation


SCHEMA = 1


@contextmanager
def fixed_frame_deadline(engine):
    """Yield after each unit so wall-clock timing cannot move the death boundary."""
    original = engine.Level.MAX_ADVANCE_TIME
    engine.Level.MAX_ADVANCE_TIME = -1
    try:
        yield
    finally:
        engine.Level.MAX_ADVANCE_TIME = original


def _identity(obj) -> str:
    return type(obj).__name__


def _unit(unit) -> dict:
    return {
        "type": _identity(unit), "name": unit.name, "x": unit.x, "y": unit.y,
        "hp": unit.cur_hp, "max_hp": unit.max_hp, "shields": unit.shields, "team": unit.team,
        "spells": [{"type": _identity(spell), "charges": spell.cur_charges,
                    "cooldown": unit.cool_downs.get(spell, 0), "cooldown_duration": spell.cool_down}
                   for spell in unit.spells],
        "buffs": [{"type": _identity(buff), "turns_left": buff.turns_left} for buff in unit.buffs],
    }


def _level(level, engine: Engine) -> dict:
    return {
        "turn": level.turn_no,
        "units": [_unit(unit) for unit in level.units],
        "terrain": ["".join(str(tile.can_walk | (tile.can_see << 1) | (tile.can_fly << 2))
                            for tile in (level.tiles[x][y] for x in range(level.width)))
                    for y in range(level.height)],
        "props": [{"type": _identity(prop), "x": prop.x, "y": prop.y,
                   **({"locked": prop.locked} if isinstance(prop, engine.Level.Portal) else {})}
                  for prop in level.props],
    }


def selection_snapshot(item, remaining, ingredients, components, legal_slots):
    return {"item": item.name, "remaining": [tag.name for tag in remaining],
            "picked": [components.index(component) for component in ingredients],
            "legal": list(legal_slots)}


def snapshot(game, engine: Engine, *, build_choice=False, shrines=False, craft_choice=False,
             rift_reroll=False, view=None) -> dict:
    player = {**_unit(game.p1), "sp": game.p1.xp}
    if build_choice:
        player["components"] = [component.name for component in game.p1.components]
        player["equipment"] = [item.name for item in game.p1.equipment]
    craft = {}
    if craft_choice:
        components = game.p1.components
        selection = getattr(game, "_riftnet_craft", None)
        menu = None
        if view:
            item = view.shop_craft_equipment
            if item is not None:
                picked = view.shop_craft_component_ingredients
                legal = [i for i, component in enumerate(components)
                         if component not in picked and view.is_valid_component(component)]
                menu = selection_snapshot(item, view.shop_craft_remaining_tags, picked, components, legal)
        elif selection is not None:
            picked = [components[i] for i in selection.picked]
            menu = selection_snapshot(selection.item, selection.remaining, picked, components, selection.legal_slots())
        craft = {"craft_selection": menu}
        player["craft_effects"] = [equipment_craft_state(item) for item in game.p1.equipment]
    shrine = {}
    if shrines:
        shop = game.cur_level.cur_shop
        options, page, _ = shrine_options(game)
        shrine = {"shrine": ({"name": shop.name, "stage": getattr(shop, "stage", 1),
                              "page": page, "items": [item.name for item in options],
                              "purchases": getattr(shop, "purchases", 0)} if shop else None)}
        player["upgrades"] = [buff.name for buff in game.p1.buffs if getattr(buff, "prereq", None)]
        player["spell_tags"] = [[tag.name for tag in spell.tags] for spell in game.p1.spells]
        player["quick_cast"] = [spell.quick_cast for spell in game.p1.spells]
    return {
        **shrine,
        **craft,
        **({"rift_rerolls": getattr(game, "rift_rerolls", 0)} if rift_reroll else {}),
        "realm": game.level_num,
        "phase": ("death" if game.gameover else "victory" if game.victory else
                  "deploy" if game.deploying else "combat"),
        "cleared": bool(game.level_cleared),
        "player": player,
        "level": _level(game.cur_level, engine),
        "preview": _level(game.next_level, engine) if game.deploying else None,
    }


def reroll_previews(game, engine):
    """Compare every generated destination after reroll, including unchosen rifts."""
    previews = []
    for x, y in open_rifts(game, engine):
        level = game.cur_level.tiles[x][y].prop.next_level
        if level is not None:
            data = json.dumps(_level(level, engine), sort_keys=True).encode("utf-8")
            previews.append({"pos": [x, y], "level_sha256": hashlib.sha256(data).hexdigest()})
    return previews


def new_trace(installation: Installation, seed: int, source: str, state: dict) -> dict:
    return {"schema": SCHEMA, "seed": seed, "source": source, "build_id": installation.build_id,
            "fingerprint": installation.fingerprint, "python": platform.python_version(),
            "hash_seed": os.environ.get("PYTHONHASHSEED"), "initial": state, "steps": []}


def append_step(trace: dict, action: Action, state: dict) -> None:
    trace["steps"].append({"action": asdict(action), "state": state})


def write_trace(path: Path, trace: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
                    encoding="utf-8")


def read_trace(path: Path) -> dict:
    trace = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(trace, dict) or trace.get("schema") != SCHEMA:
        raise ValueError(f"Unsupported replay format: {path}")
    return trace


def require_matching_engine(installation: Installation, trace: dict) -> None:
    if trace["fingerprint"] != installation.fingerprint:
        raise ValueError("Replay was recorded with different engine source files.")


def _heuristic(session: HeadlessSession, slots: tuple[int, ...], rng: random.Random) -> Action:
    game, engine = session.game, session.engine
    actions = {decode(slot) for slot in slots}
    if game.deploying:
        preferred = Action("deploy", *game.next_level.start_pos)
        return preferred if preferred in actions else decode(slots[0])

    player, level = game.p1, game.cur_level
    enemies = [u for u in level.units if u.cur_hp > 0 and engine.Level.are_hostile(player, u)]
    for enemy in enemies:
        spell = Action("cast", enemy.x, enemy.y)
        if spell in actions:
            return spell

    targets = enemies or [prop for prop in level.props if isinstance(prop, engine.Level.Portal)]
    moves = [decode(slot) for slot in slots if slot < PASS_SLOT]
    if moves and rng.random() < 0.90:
        if targets and rng.random() < 0.80:
            return min(moves, key=lambda move: min(
                max(abs(player.x + move.x - target.x), abs(player.y + move.y - target.y))
                for target in targets))
        return rng.choice(moves)
    return Action("pass")


def record(installation: Installation, seed: int, max_steps: int, *, policy: str = "heuristic",
           sample_deployment: bool = False, rift_choice: bool = False, build_choice: bool = False,
           full_info: bool = False, start_spell: str | None = None, forced_prob: float = 0.0, forced_max: int = 3,
           shop_anytime: bool = False, shrines: bool = False, bonus_practice: float = 0.0,
           craft_choice: bool = False, rift_reroll: bool = False, pin_unit_hashes: bool = False) -> dict:
    if rift_reroll and not rift_choice:
        raise ValueError("rift_reroll requires rift_choice")
    if rift_choice or build_choice or forced_prob or forced_max != 3 or shop_anytime or shrines or bonus_practice or craft_choice:
        return _record_phases(installation, seed, max_steps, policy, sample_deployment, rift_choice,
                              build_choice, start_spell, forced_prob, forced_max, full_info, shop_anytime, shrines, bonus_practice, craft_choice, rift_reroll, pin_unit_hashes)
    starting = start_spell
    if starting == "random":
        from numpy.random import default_rng

        start_rng = default_rng(seed)

        def starting(game):
            return random_starting_spell(game, start_rng)
    rng = random.Random(seed ^ 0x12345678)
    with HeadlessSession(installation, pin_unit_hashes=pin_unit_hashes) as session:
        session.reset(seed, start_spell=starting)
        game, engine = session.game, session.engine
        if full_info:
            from .env import _occupied_tiles
            from .full_info import observe_full_info
            from .tactical import TacticalOverlay

            tactical = TacticalOverlay()
            revision = 0

            def observe():
                nonlocal revision
                level = game.next_level if game.deploying else game.cur_level
                with session.scope():
                    observe_full_info(game, level, engine.Level, _occupied_tiles)
                    tactical.observe(level, game.p1, engine.Level, revision)
                revision += 1

            observe()
        trace = new_trace(installation, seed, "headless", snapshot(game, engine))
        if pin_unit_hashes:
            trace["pin_unit_hashes"] = True
        if start_spell is not None:
            trace["start_spell"] = session.starting_spell
        for _ in range(max_steps):
            if game.level_num >= 2 or game.gameover or game.victory:
                break
            slots = session.slots()
            if policy == "random" or (sample_deployment and game.deploying):
                action = decode(rng.choice(slots))
            else:
                action = _heuristic(session, slots, rng)
            session.step(action)
            if full_info:
                observe()
            append_step(trace, action, snapshot(game, engine))
    return trace


def _record_phases(installation, seed, max_steps, policy, sample_deployment, rift_choice, build_choice,
                   start_spell, forced_prob, forced_max, full_info, shop_anytime, shrines, bonus_practice,
                   craft_choice, rift_reroll, pin_unit_hashes):
    from .env import RiftEnv
    from .policies import explorer

    rng = random.Random(seed ^ 0x12345678)
    build_choice = build_choice or shop_anytime or craft_choice
    # Include the first shop after deployment in opt-in traces.
    env = RiftEnv(installation.path, max_steps=max_steps, until_realm=4 if craft_choice else 3, auto_spend=True, portal_info=rift_choice,
                  auto_preview=rift_choice, rift_choice=rift_choice, build_choice=build_choice, full_info=full_info,
                  start_spell=start_spell, forced_prob=forced_prob, forced_max=forced_max,
                  shop_anytime=shop_anytime, shrines=shrines, bonus_practice=bonus_practice, craft_choice=craft_choice,
                  rift_reroll=rift_reroll, pin_unit_hashes=pin_unit_hashes)

    def state(action=None):
        game, engine = env.session.game, env.session.engine
        result = snapshot(game, engine, build_choice=build_choice, shrines=shrines,
                          craft_choice=craft_choice, rift_reroll=rift_reroll)
        if action is not None and action.kind == "reroll_rifts":
            result["reroll_previews"] = reroll_previews(game, engine)
        return result

    forced = []

    def capture(action):
        forced.append((action, state()))

    def append_batch(trace, action=None):
        # The env buys before returning the next policy observation. Record each purchase
        # separately, using its pre-purchase state as the preceding action's result.
        for purchase, before in forced:
            if action is not None:
                append_step(trace, action, before)
            action = purchase
        if action is not None:
            append_step(trace, action, state(action))
        forced.clear()

    if forced_prob or bonus_practice:
        env._before_forced_buy = capture
    with ExitStack() as stack:
        stack.callback(env.close)
        if shop_anytime or shrines or bonus_practice or craft_choice:
            with env.session.scope():
                stack.enter_context(fixed_frame_deadline(_load_engine(installation)))
        obs, info = env.reset(seed=seed)
        game, engine = env.session.game, env.session.engine
        trace = new_trace(installation, seed, "headless", forced[0][1] if forced else state())
        trace.update(rift_choice=rift_choice, build_choice=build_choice)
        if rift_reroll:
            trace["rift_reroll"] = True
        if pin_unit_hashes:
            trace["pin_unit_hashes"] = True
        if shop_anytime or shrines or bonus_practice or craft_choice:
            trace["fixed_frame_deadline"] = True
        for key, value in (("shop_anytime", shop_anytime), ("shrines", shrines), ("bonus_practice", bonus_practice), ("craft_choice", craft_choice)):
            if value:
                trace[key] = value
        if start_spell is not None:
            trace["start_spell"] = env.session.starting_spell
        append_batch(trace)
        cancelled = False
        while True:
            slots = tuple(info["action_mask"].nonzero()[0].tolist())
            purchase_slots = ()
            if shop_anytime and policy == "heuristic":
                # Exercise distinct GUI contexts across the validation panel. Some seeds
                # save their first realm's SP through clear, or through deployment as well.
                timing = seed % 3
                defer = (game.level_num == 1 and game.level_cleared
                         and (timing == 2 or (timing == 1 and not game.deploying)))
                purchase_slots = tuple(slot for slot in slots if SHOP_OFFSET <= slot < SHOP_DONE)
                if defer:
                    slots = tuple(slot for slot in slots if slot not in purchase_slots)
                    purchase_slots = ()
            craft_slots = tuple(i for i in slots if EQUIPMENT_OFFSET <= i < SHOP_DONE) if craft_choice else ()
            if REROLL_RIFTS in slots and (policy == "heuristic" or len(slots) == 1):
                # Exercise the reroll while keeping the existing random policy for its panel.
                slot = REROLL_RIFTS
            elif slots[0] >= CRAFT_OFFSET:
                if not cancelled and seed % 2:
                    slot = CRAFT_CANCEL
                    cancelled = True
                else:
                    preferred = obs["craft_prior"].nonzero()[0]
                    slot = CRAFT_OFFSET + int(preferred[0]) if len(preferred) else slots[0]
            elif craft_slots and policy == "heuristic":
                slot = craft_slots[0]
            elif purchase_slots:
                slot = max(purchase_slots, key=lambda i: (obs["shop_items"][i - SHOP_OFFSET, -1],
                                                         -obs["shop_items"][i - SHOP_OFFSET, 2]))
            elif policy == "random" or (sample_deployment and game.deploying):
                slot = rng.choice(slots)
            elif slots[0] >= SHRINE_OFFSET:
                slot = next((slot for slot in slots if decode(slot).kind == "shrine_pick"), slots[0])
            elif slots[0] >= SHOP_OFFSET:
                items = obs["shop_items"]
                slot = max(slots, key=lambda i: (items[i - SHOP_OFFSET, -1] >= 0.5,
                                                  EQUIPMENT_OFFSET <= i < SHOP_DONE,
                                                  UPGRADE_OFFSET <= i < EQUIPMENT_OFFSET,
                                                  items[i - SHOP_OFFSET, -1],
                                                  -items[i - SHOP_OFFSET, 2]))
            elif slots[0] >= RIFT_OFFSET:
                slot = rng.choice(slots)
            else:
                with env.session.scope():
                    slot = explorer(env.session, slots, rng, chosen_rift=env._chosen_rift if rift_choice else None,
                                    collect_components=build_choice,
                                    collect_shrines=shrines)
            obs, _, terminated, truncated, info = env.step(slot)
            append_batch(trace, decode(slot))
            if terminated or truncated:
                return trace


def settle_replay_phases(game, engine, trace, previewed):
    if game.gameover or game.victory:
        return
    if trace.get("rift_choice") and game.level_cleared and not game.deploying:
        preview_open_rifts(game, engine.Level, previewed)
    if any(key in trace for key in ("rift_choice", "build_choice", "shrines", "bonus_practice")):
        if not trace.get("shrines"):
            close_shop(game)
        if not trace.get("build_choice") and not game.cur_level.cur_shop:
            spend_sp(game, engine)


def play(installation: Installation, trace: dict) -> dict:
    require_matching_engine(installation, trace)
    with HeadlessSession(installation, pin_unit_hashes=trace.get("pin_unit_hashes", False)) as session:
        with session.scope():
            engine = _load_engine(installation)
        frame_scope = fixed_frame_deadline(engine) if trace.get("fixed_frame_deadline") else nullcontext()
        with frame_scope:
            return _play(session, installation, trace)


def _play(session, installation, trace):
    session.reset(trace["seed"], start_spell=trace.get("start_spell"))
    game, engine = session.game, session.engine
    build_choice = trace.get("build_choice", False)
    shrines = trace.get("shrines", False)
    if shrines:
        preserve_shop_slots(game)

    craft_choice = trace.get("craft_choice", False)

    rift_reroll = trace.get("rift_reroll", False)

    def state(action=None):
        result = snapshot(game, engine, build_choice=build_choice, shrines=shrines,
                          craft_choice=craft_choice, rift_reroll=rift_reroll)
        if action is not None and action.kind == "reroll_rifts":
            result["reroll_previews"] = reroll_previews(game, engine)
        return result

    result = new_trace(installation, trace["seed"], "headless", state())
    if "rift_choice" in trace or "build_choice" in trace:
        result.update(rift_choice=trace.get("rift_choice", False), build_choice=build_choice)
    for key in ("start_spell", "shop_anytime", "shrines", "bonus_practice", "craft_choice", "fixed_frame_deadline", "rift_reroll", "pin_unit_hashes"):
        if key in trace:
            result[key] = trace[key]
    previewed = set()
    for entry in trace["steps"]:
        action = Action(**entry["action"])
        try:
            if action.kind == "reroll_rifts" and not rift_reroll:
                raise IllegalAction("Rift reroll is disabled for this trace.")
            with session.scope():
                session._step(action, shop_anytime=trace.get("shop_anytime", False), craft_choice=craft_choice)
                if action.kind == "choose_rift":
                    bind_rift(game, engine, (action.x, action.y))
                elif action.kind == "reroll_rifts":
                    previewed.clear()
                    preview_open_rifts(game, engine.Level, previewed)
                elif action.kind == "deploy":
                    previewed.clear()
                elif game.deploying:
                    previewed.add(game.cur_level.cur_portal)
                if action.kind not in DECISION_ACTIONS:
                    settle_replay_phases(game, engine, trace, previewed)
        except IllegalAction as exc:
            result["error"] = str(exc)
            break
        append_step(result, action, state(action))
    return result


def _first_difference(expected, actual, path: str):
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(expected.keys() | actual.keys()):
            if key not in expected or key not in actual:
                return {"path": f"{path}.{key}", "missing_from": "actual" if key in expected else "expected"}
            diff = _first_difference(expected[key], actual[key], f"{path}.{key}")
            if diff:
                return diff
    elif isinstance(expected, list) and isinstance(actual, list):
        for index, (left, right) in enumerate(zip(expected, actual)):
            diff = _first_difference(left, right, f"{path}[{index}]")
            if diff:
                return diff
        if len(expected) != len(actual):
            return {"path": f"{path}.length", "expected": len(expected), "actual": len(actual)}
    elif expected != actual:
        return {"path": path, "expected": expected, "actual": actual}
    return None


def compare(expected: dict, actual: dict) -> dict:
    for key in ("seed", "fingerprint"):
        if expected[key] != actual[key]:
            raise ValueError(f"Cannot compare replays with different {key} values.")
    diff = _first_difference(expected["initial"], actual["initial"], "initial")
    if diff:
        return {"matched": False, "step": 0, **diff}
    for index, (left, right) in enumerate(zip(expected["steps"], actual["steps"]), start=1):
        diff = _first_difference(left, right, "step")
        if diff:
            return {"matched": False, "step": index, "action": left["action"], **diff}
    diff = _first_difference(len(expected["steps"]), len(actual["steps"]), "steps.length")
    if diff or expected.get("error") or actual.get("error"):
        step = min(len(expected["steps"]), len(actual["steps"])) + 1
        return {"matched": False, "step": step, **(diff or {}),
                "expected_error": expected.get("error"), "actual_error": actual.get("error")}
    return {"matched": True, "steps": len(expected["steps"])}


def summarize(trace: dict) -> dict:
    end = trace["steps"][-1]["state"] if trace["steps"] else trace["initial"]
    return {"seed": trace["seed"], "build_id": trace["build_id"], "source": trace["source"],
            "realm": end["realm"], "phase": end["phase"], "steps": len(trace["steps"]),
            "actions": dict(Counter(step["action"]["kind"] for step in trace["steps"])),
            **({"error": trace["error"]} if "error" in trace else {})}
