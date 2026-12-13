"""Scripted policies for full-run measurements."""

import random

from .adapter import MAX_SPELLS, MOVES, PASS_SLOT, Action, HeadlessSession, action_slot, decode

HEAL_BELOW = 0.5
SUMMON_SCORE = 30  # a summon placed by the engine's AI targeting counts like ~30 damage


def _best_cast(session: HeadlessSession, legal: set[int]) -> int | None:
    """Pick the spell and target with the most expected damage, using the engine's monster AI targeting."""
    game, engine = session.game, session.engine
    Level = engine.Level
    player, level = game.p1, game.cur_level
    hurt = player.cur_hp < HEAL_BELOW * player.max_hp
    best = None
    with session.scope():
        # get_ai_target shuffles with the level RNG; restore it (and the engine's module RNG) so the
        # policy leaves no trace in the game.
        state, module_state = level.random.getstate(), random.getstate()
        try:
            for index, spell in enumerate(player.spells[:MAX_SPELLS]):
                if not spell.can_pay_costs():
                    continue
                damage = spell.get_stat("damage") or 0
                heals = spell.self_target and not damage and "Heal" in spell.name
                if heals and not hurt:
                    continue
                summons = not damage and not heals and Level.Tags.Conjuration in spell.tags
                target = spell.get_ai_target()
                if target is None:
                    continue
                slot = action_slot(Action("cast", target.x, target.y, index))
                if slot not in legal:
                    continue
                if heals:
                    score = float("inf")
                elif summons:
                    # Only when an enemy is in sight, so charges are not spent on an empty realm.
                    if not any(Level.are_hostile(player, unit) and level.can_see(player.x, player.y, unit.x, unit.y)
                               for unit in level.units):
                        continue
                    score = SUMMON_SCORE
                else:
                    tiles = spell.get_impacted_tiles(target.x, target.y)
                    if not spell.self_target and any((p.x, p.y) == (player.x, player.y) for p in tiles):
                        continue  # would hit the wizard
                    hits = sum(1 for p in tiles if (unit := level.get_unit_at(p.x, p.y)) is not None
                               and Level.are_hostile(player, unit))
                    if not hits or not damage:
                        continue
                    score = damage * hits
                if best is None or score > best[0]:
                    best = (score, slot)
        finally:
            level.random.setstate(state)
            random.setstate(module_state)
    return best[1] if best else None


def _realm_strength(level, Level) -> int:
    """Total max HP of the non-player units waiting in a generated realm."""
    return sum(unit.max_hp for unit in level.units if unit.team != Level.TEAM_PLAYER)


def _target_portal(session: HeadlessSession, portals: list, choice: str, rng: random.Random):
    """The rift to head for on this realm, chosen once and remembered on the level.

    "easiest"/"hardest" peek: they generate each rift's realm the way entering it does (the engine
    caches it on the portal, so a later visit finds the same realm) and compare enemy HP.
    """
    level, Level = session.game.cur_level, session.engine.Level
    chosen = getattr(level, "_riftnet_portal", None)
    if chosen in portals:
        return chosen
    if choice == "random":
        chosen = rng.choice(portals)
    else:
        with session.scope():
            for portal in portals:
                if portal.next_level is None:
                    portal.next_level = portal.level_gen_params.make_level()
            strength = {id(p): _realm_strength(p.next_level, Level) for p in portals}
        pick = min if choice == "easiest" else max
        chosen = pick(portals, key=lambda p: strength[id(p)])
    level._riftnet_portal = chosen
    return chosen


def explorer(session: HeadlessSession, slots: tuple[int, ...], rng: random.Random,
             portal_choice: str = "nearest", *, chosen_rift=None, collect_components=False, collect_shrines=False) -> int:
    """Cast the best spell available, otherwise walk the engine's path to the next goal.

    Goals, in order: hostile units, Memory Orbs and Ruby Hearts once the realm is clear, then the
    nearest open rift. (Passing while mobile enemies approach instead of advancing was tried and
    reached fewer realms: mean 2.1 against 2.6 on seeds 100000-100199.)
    """
    game, engine = session.game, session.engine
    legal = set(slots)
    if game.deploying:
        start = action_slot(Action("deploy", *game.next_level.start_pos))
        return start if start in legal else slots[0]

    cast = _best_cast(session, legal)
    if cast is not None:
        return cast

    Level = engine.Level
    player, level = game.p1, game.cur_level
    enemies = [unit for unit in level.units if unit.cur_hp > 0 and Level.are_hostile(player, unit)]
    if enemies:
        goals = enemies
    else:
        goals = [prop for prop in level.props if isinstance(prop, (Level.MemoryOrb, Level.HeartDot))]
        if not goals and collect_components:
            goals = [prop for prop in level.props if isinstance(prop, Level.ComponentPickup)]
        if not goals and collect_shrines:
            goals = [prop for prop in level.props if
                     (isinstance(prop, Level.Shop) and prop.name in
                      ("Scroll of Spells", "Bookshelf", "Tavern", "Equipment Chest", "Shrine of Haste"))
                     and (prop.x, prop.y) != (player.x, player.y)]
        if not goals:
            goals = [prop for prop in level.props if isinstance(prop, Level.Portal) and not prop.locked]
            if chosen_rift is not None:
                goals = [prop for prop in goals if (prop.x, prop.y) == chosen_rift]
            if goals and portal_choice != "nearest":
                goals = [_target_portal(session, goals, portal_choice, rng)]
    moves = [slot for slot in slots if slot < PASS_SLOT]
    if not goals or not moves:
        return PASS_SLOT
    if rng.random() < 0.05:
        return rng.choice(moves)

    best = None
    with session.scope():
        for goal in goals:
            path = level.find_path(player, Level.Point(goal.x, goal.y), player, pythonize=True)
            if path and (best is None or len(path) < len(best)):
                best = path
    if best:
        delta = (best[0].x - player.x, best[0].y - player.y)
        step = MOVES.index(delta) if delta in MOVES else None
        if step in legal:
            return step
    # No usable path: step greedily towards the nearest goal.
    return min(moves, key=lambda slot: min(
        max(abs(player.x + decode(slot).x - goal.x), abs(player.y + decode(slot).y - goal.y)) for goal in goals))
