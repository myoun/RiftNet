"""Run the native engine from one decision boundary to the next."""

from contextlib import contextmanager
from dataclasses import dataclass
import gc
import importlib
from itertools import count
import math
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from threading import RLock
from types import ModuleType
from typing import Literal
import warnings
from weakref import WeakKeyDictionary

import numpy as np

from .install import Installation
from .unit_hashes import install_unit_hashes, unit_hash_scope


LEVEL_SIZE = 18
TILES = LEVEL_SIZE ** 2
MAX_SPELLS = 10  # the engine's MAX_SPELLS; slot k is the k-th spell the wizard learned
MOVES = tuple((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy)
PASS_SLOT = len(MOVES)
CAST_OFFSET = PASS_SLOT + 1
DEPLOY_OFFSET = CAST_OFFSET + MAX_SPELLS * TILES
ABORT_DEPLOY = DEPLOY_OFFSET + TILES
ACTION_COUNT = ABORT_DEPLOY + 1
SPELL_CATALOG_SIZE = 256  # spell ids are one-based, with zero reserved
EQUIPMENT_COUNT = 365
UPGRADES_PER_SPELL = 6
RIFT_OFFSET = ACTION_COUNT
SHOP_OFFSET = RIFT_OFFSET + TILES
UPGRADE_OFFSET = SHOP_OFFSET + SPELL_CATALOG_SIZE - 1
EQUIPMENT_OFFSET = UPGRADE_OFFSET + MAX_SPELLS * UPGRADES_PER_SPELL
SHOP_DONE = EQUIPMENT_OFFSET + EQUIPMENT_COUNT
SHOP_ACTIONS = ("buy_spell", "buy_upgrade", "craft", "shop_done")
SHRINE_OFFSET = SHOP_DONE + 1
SHRINE_PAGE_SIZE = 32
SHRINE_CONTROLS = ("shrine_back", "shrine_open", "shrine_prev", "shrine_next")
SHRINE_ACTIONS = ("shrine_pick", *SHRINE_CONTROLS)
SHRINE_END = SHRINE_OFFSET + SHRINE_PAGE_SIZE + len(SHRINE_CONTROLS)
CRAFT_OFFSET = SHRINE_END
COMPONENT_SLOTS = 256
CRAFT_CANCEL = CRAFT_OFFSET + COMPONENT_SLOTS
REROLL_RIFTS = CRAFT_CANCEL + 1
REROLL_METRICS = ("rift_rerolls", "reroll_available_realms", "rerolled_realms")
CRAFT_ACTIONS = ("component_pick", "craft_cancel")
BONUS_ACTIONS = ("bonus_spell", "bonus_upgrade")
DECISION_ACTIONS = (*SHOP_ACTIONS, "choose_rift", *SHRINE_ACTIONS, *BONUS_ACTIONS, *CRAFT_ACTIONS, "reroll_rifts")
AUTOMATIC_SHRINES = {"ShrineOfPerfection", "SpiderShrine", "SoulShrine"}
MAX_ADVANCES = 10_000

_lock = RLock()
_install_path: Path | None = None
_Y, _X = np.mgrid[:LEVEL_SIZE, :LEVEL_SIZE]
_terrain = WeakKeyDictionary()


def terrain_grids(level):
    # Engine terrain setters increment this generation whenever either flag changes.
    generation = level.terrain_generation
    cached = _terrain.get(level)
    if cached is None or cached[0] != generation:
        grids = np.empty((2, level.height, level.width), dtype=bool)
        for tile in level.iter_tiles():
            grids[0, tile.y, tile.x] = tile.can_walk
            grids[1, tile.y, tile.x] = tile.can_see
        grids.flags.writeable = False
        _terrain[level] = generation, grids
        return grids
    return cached[1]


class EngineError(RuntimeError):
    pass


class IllegalAction(ValueError):
    pass


@dataclass(frozen=True)
class Action:
    kind: Literal["move", "pass", "cast", "deploy", "abort_deploy",
                  "choose_rift", "buy_spell", "buy_upgrade", "craft", "shop_done",
                  "shrine_pick", "shrine_back", "shrine_open", "shrine_prev", "shrine_next",
                  "bonus_spell", "bonus_upgrade", "component_pick", "craft_cancel", "reroll_rifts"]
    x: int = 0
    y: int = 0
    spell: int = 0  # index into the wizard's spell list, for casts


@dataclass(frozen=True)
class Engine:
    Game: type
    Level: ModuleType
    MagicMissile: type


def _offline_platform() -> ModuleType:
    platform = ModuleType("SteamAdapter")

    def resolve(name):
        if name == "record_win":
            return lambda *args, **kwargs: (set(), set())
        if name == "get_installed_workshop_items":
            return lambda: []
        if name in ("get_stat", "get_num_slain"):
            return lambda *args, **kwargs: 0
        if (name in ("is_outfit_unlocked", "get_trial_status", "check_bestiary_ach")
                or name.startswith(("record_", "unlock_", "has_", "set_presence_"))):
            return lambda *args, **kwargs: False
        raise AttributeError(name)

    platform.__getattr__ = resolve
    return platform


def _load_engine(installation: Installation) -> Engine:
    global _install_path
    if _install_path is None:
        if any(name in sys.modules for name in ("Game", "Level", "Spells", "SteamAdapter")):
            raise EngineError("A game module is already loaded. Start a fresh Python process.")
        sys.modules["SteamAdapter"] = _offline_platform()
        _install_path = installation.path
    if _install_path != installation.path:
        raise EngineError("Use a separate process for each game installation.")

    try:
        game = importlib.import_module("Game")
        level = importlib.import_module("Level")
        spells = importlib.import_module("Spells")
    except ImportError as exc:
        raise EngineError(f"Could not import the local game engine: {exc}") from exc
    return Engine(game.Game, level, spells.MagicMissile)


def at_boundary(game) -> bool:
    return game.gameover or game.victory or game.is_awaiting_input()


def starting_spell_pool(game) -> tuple[str, ...]:
    return tuple(spell.name for spell in game.all_player_spells if game.can_shop(spell))


def starting_spell_item(game, engine: Engine, name: str | None):
    for spell in game.all_player_spells:
        if (type(spell) is engine.MagicMissile if name is None else spell.name == name):
            return spell
    raise EngineError(f"Unknown starting spell: {name or 'Magic Missile'}")


def buy_starting_spell(game, engine: Engine, name: str | None = None) -> str:
    spell = starting_spell_item(game, engine, name)
    if not game.try_shop(spell):
        raise EngineError(f"Could not purchase starting spell: {spell.name}")
    return spell.name


def random_starting_spell(game, rng, pool=None) -> str:
    affordable = starting_spell_pool(game)
    if pool is None:
        pool = affordable
    if not pool or any(name not in affordable for name in pool):
        raise ValueError("start_pool must contain affordable starting spells")
    return pool[int(rng.integers(len(pool)))]


def spell_at(game, index: int):
    spells = game.p1.spells
    return spells[index] if 0 <= index < min(len(spells), MAX_SPELLS) else None


def cast_opportunities(mask):
    """A spell has one opportunity per decision with any legal target."""
    return np.flatnonzero(mask[CAST_OFFSET:DEPLOY_OFFSET].reshape(MAX_SPELLS, TILES).any(axis=1))


def decode(slot: int) -> Action:
    if not 0 <= slot <= REROLL_RIFTS:
        raise IllegalAction(f"Action slot out of range: {slot}")
    if slot < PASS_SLOT:
        return Action("move", *MOVES[slot])
    if slot == PASS_SLOT:
        return Action("pass")
    if slot < DEPLOY_OFFSET:
        spell, tile = divmod(slot - CAST_OFFSET, TILES)
        y, x = divmod(tile, LEVEL_SIZE)
        return Action("cast", x, y, spell)
    if slot == ABORT_DEPLOY:
        return Action("abort_deploy")
    if slot < RIFT_OFFSET:
        y, x = divmod(slot - DEPLOY_OFFSET, LEVEL_SIZE)
        return Action("deploy", x, y)
    if slot < SHOP_OFFSET:
        y, x = divmod(slot - RIFT_OFFSET, LEVEL_SIZE)
        return Action("choose_rift", x, y)
    if slot < UPGRADE_OFFSET:
        return Action("buy_spell", spell=slot - SHOP_OFFSET)
    if slot < EQUIPMENT_OFFSET:
        spell, upgrade = divmod(slot - UPGRADE_OFFSET, UPGRADES_PER_SPELL)
        return Action("buy_upgrade", x=upgrade, spell=spell)
    if slot < SHOP_DONE:
        return Action("craft", x=slot - EQUIPMENT_OFFSET)
    if slot == SHOP_DONE:
        return Action("shop_done")
    if CRAFT_OFFSET <= slot < CRAFT_CANCEL:
        return Action("component_pick", x=slot - CRAFT_OFFSET)
    if slot == CRAFT_CANCEL:
        return Action("craft_cancel")
    if slot == REROLL_RIFTS:
        return Action("reroll_rifts")
    index = slot - SHRINE_OFFSET
    if index < SHRINE_PAGE_SIZE:
        return Action("shrine_pick", x=index)
    return Action(SHRINE_CONTROLS[index - SHRINE_PAGE_SIZE])


def action_slot(action: Action) -> int:
    if action.kind in ("pass", "abort_deploy") and (action.x, action.y, action.spell) == (0, 0, 0):
        return PASS_SLOT if action.kind == "pass" else ABORT_DEPLOY
    if action.kind == "move" and (action.x, action.y) in MOVES and action.spell == 0:
        return MOVES.index((action.x, action.y))
    if action.kind in ("cast", "deploy") and 0 <= action.x < LEVEL_SIZE and 0 <= action.y < LEVEL_SIZE:
        tile = action.y * LEVEL_SIZE + action.x
        if action.kind == "cast" and 0 <= action.spell < MAX_SPELLS:
            return CAST_OFFSET + action.spell * TILES + tile
        if action.kind == "deploy" and action.spell == 0:
            return DEPLOY_OFFSET + tile
    if action.kind == "choose_rift" and action.spell == 0 and 0 <= action.x < LEVEL_SIZE and 0 <= action.y < LEVEL_SIZE:
        return RIFT_OFFSET + action.y * LEVEL_SIZE + action.x
    if action.kind == "buy_spell" and action.x == action.y == 0 and 0 <= action.spell < SPELL_CATALOG_SIZE - 1:
        return SHOP_OFFSET + action.spell
    if action.kind == "buy_upgrade" and action.y == 0 and 0 <= action.spell < MAX_SPELLS and 0 <= action.x < UPGRADES_PER_SPELL:
        return UPGRADE_OFFSET + action.spell * UPGRADES_PER_SPELL + action.x
    if action.kind == "craft" and action.spell == action.y == 0 and 0 <= action.x < EQUIPMENT_COUNT:
        return EQUIPMENT_OFFSET + action.x
    if action.kind == "shop_done" and (action.x, action.y, action.spell) == (0, 0, 0):
        return SHOP_DONE
    if action.kind == "shrine_pick" and action.y == action.spell == 0 and 0 <= action.x < SHRINE_PAGE_SIZE:
        return SHRINE_OFFSET + action.x
    if action.kind in SHRINE_CONTROLS and action.x == action.y == action.spell == 0:
        return SHRINE_OFFSET + SHRINE_PAGE_SIZE + SHRINE_CONTROLS.index(action.kind)
    if action.kind == "component_pick" and action.y == action.spell == 0 and 0 <= action.x < COMPONENT_SLOTS:
        return CRAFT_OFFSET + action.x
    if action.kind == "craft_cancel" and action.x == action.y == action.spell == 0:
        return CRAFT_CANCEL
    if action == Action("reroll_rifts"):
        return REROLL_RIFTS
    raise IllegalAction(f"Invalid action: {action}")


def action_count(*, portal_info=False, rift_choice=False, build_choice=False, shop_anytime=False, shrines=False,
                 craft_choice=False, rift_reroll=False):
    if rift_reroll:
        return REROLL_RIFTS + 1
    if craft_choice:
        return CRAFT_CANCEL + 1
    if shrines:
        return SHRINE_END
    if build_choice or shop_anytime:
        return SHOP_DONE + int(not shop_anytime)
    if rift_choice:
        return SHOP_OFFSET
    return ACTION_COUNT if portal_info else ABORT_DEPLOY


def can_reroll_rifts(game):
    return (game.level_cleared and not (game.deploying or game.gameover or game.victory)
            and getattr(game, "rift_rerolls", 0) > 0 and not game.cur_level.cur_shop
            and game.is_awaiting_input())


def open_rifts(game, engine):
    level = game.cur_level
    return tuple((p.x, p.y) for p in level.props
                 if isinstance(p, engine.Level.Portal) and not p.locked and level.tiles[p.x][p.y].prop is p)


def _ignore_portal_entry(player):
    pass


def bind_rift(game, engine, target):
    # Displacement spells and equipment callbacks also use the portal entry hook.
    # Keep their movement effects but prevent a different rift from opening.
    level = game.cur_level
    for x, y in open_rifts(game, engine):
        if (x, y) != target:
            level.tiles[x][y].prop.on_player_enter = _ignore_portal_entry


def preview_open_rifts(game, Level, previewed):
    for prop in game.cur_level.props:
        if isinstance(prop, Level.Portal) and not prop.locked and prop not in previewed:
            if prop.next_level is None:
                prop.next_level = prop.level_gen_params.make_level()
            previewed.add(prop)


def preserve_shop_slots(game):
    """Track original slot positions when a shrine permanently removes catalog entries."""
    game._riftnet_shop_catalogs = (tuple(game.all_player_spells), tuple(game.all_player_items))


def indexed_catalog(game, equipment=False):
    active = game.all_player_items if equipment else game.all_player_spells
    originals = getattr(game, "_riftnet_shop_catalogs", None)
    if originals is None:
        return enumerate(active)
    original = originals[equipment]
    if len(original) == len(active):
        return enumerate(original)
    available = set(active)
    return ((index, item) for index, item in enumerate(original) if item in available)


def shop_items(game):
    """Catalog coordinates shared by the mask, observation and action decoder."""
    for index, spell in indexed_catalog(game):
        yield SHOP_OFFSET + index, spell
    for index, spell in enumerate(game.p1.spells[:MAX_SPELLS]):
        for upgrade_index, upgrade in enumerate(spell.spell_upgrades):
            yield UPGRADE_OFFSET + index * UPGRADES_PER_SPELL + upgrade_index, upgrade
    for index, item in indexed_catalog(game, equipment=True):
        yield EQUIPMENT_OFFSET + index, item


def shop_item(game, action):
    if hasattr(game, "_riftnet_shop_catalogs") and action.kind in ("buy_spell", "craft"):
        equipment = action.kind == "craft"
        catalog = game._riftnet_shop_catalogs[equipment]
        active = game.all_player_items if equipment else game.all_player_spells
        index = action.x if equipment else action.spell
        return catalog[index] if 0 <= index < len(catalog) and catalog[index] in active else None
    if action.kind == "buy_spell":
        catalog, index = game.all_player_spells, action.spell
    elif action.kind == "buy_upgrade":
        spell = spell_at(game, action.spell)
        catalog, index = spell.spell_upgrades if spell is not None else (), action.x
    else:
        catalog, index = game.all_player_items, action.x
    return catalog[index] if 0 <= index < len(catalog) else None


def component_requirements(item):
    return [tag for tag, amount in item.recipe for _ in range(amount)]


def component_legal(component, remaining, any_tag):
    return any_tag in remaining or any(tag in remaining for tag in component.tags)


def spend_component_tags(component, remaining, any_tag):
    for tag in component.tags:
        if tag in remaining:
            remaining.remove(tag)
        elif any_tag in remaining:
            remaining.remove(any_tag)


def craft_components(game, engine, item, *, remaining=None, picked=()):
    """Pick components in GUI selection order, minimizing wasted tags at each pick."""
    any_tag = engine.Level.Tags.Any
    requirements = component_requirements(item) if remaining is None else remaining
    components = game.p1.components

    def choose(remaining, available):
        if not remaining:
            return []
        options = []
        for index in available:
            tags = list(remaining)
            spend_component_tags(components[index], tags, any_tag)
            consumed = len(remaining) - len(tags)
            if consumed:
                options.append((len(components[index].tags) - consumed, index, tags))
        for _, index, tags in sorted(options):
            rest = choose(tags, tuple(i for i in available if i != index))
            if rest is not None:
                return [components[index], *rest]
        return None

    return choose(requirements, tuple(i for i in range(len(components)) if i not in picked))


class CraftSelection:
    def __init__(self, game, engine, item):
        self.item = item
        self.remaining = component_requirements(item)
        self.components = tuple(game.p1.components)
        if len(self.components) > COMPONENT_SLOTS:
            raise ValueError(f"Craft inventory exceeds {COMPONENT_SLOTS} component slots")
        self.any_tag = engine.Level.Tags.Any
        self.picked = []
        self.prior = craft_components(game, engine, item)

    def legal_slots(self):
        return [i for i, component in enumerate(self.components)
                if i not in self.picked and component_legal(component, self.remaining, self.any_tag)]

    def pick(self, slot):
        if slot not in self.legal_slots():
            raise IllegalAction(f"Illegal component slot: {slot}")
        self.picked.append(slot)
        spend_component_tags(self.components[slot], self.remaining, self.any_tag)


CRAFT_METRICS = ("component_picks", "craft_cancels", "crafts_off_rule", "component_effects")


CRAFT_EFFECT_FIELDS = ("tags", "trigger_tags", "damage", "duration", "radius", "num_summons",
                       "resists", "tag_bonuses", "tag_bonuses_pct", "global_bonuses",
                       "global_bonuses_pct", "spell_bonuses", "owner_triggers", "global_triggers",
                       "crafting_input_fns")


def equipment_craft_state(equipment):
    """Snapshot the gameplay fields modified by this build's component hooks."""
    def stable(value):
        if isinstance(value, dict):
            return {stable(key): stable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [stable(item) for item in value]
        if isinstance(value, (bool, int, float, str)) or value is None:
            return value
        return getattr(value, "__qualname__", getattr(value, "name", type(value).__name__))

    return {field: stable(getattr(equipment, field)) for field in CRAFT_EFFECT_FIELDS
            if hasattr(equipment, field)}


def complete_craft(game, selection, metrics):
    ingredients = [selection.components[i] for i in selection.picked]
    # Observe each hook in the real purchase, after on_pre_craft.
    def observe(hook):
        def run(player, equipment):
            before = equipment_craft_state(equipment)
            hook(player, equipment)
            metrics["component_effects"] += equipment_craft_state(equipment) != before
        return run

    overrides = []
    try:
        if metrics is not None:
            for component in ingredients:
                overrides.append((component, vars(component).get("on_craft")))
                component.on_craft = observe(component.on_craft)
        game.shop_craft_component_ingredients = ingredients.copy()
        if not game.try_shop(selection.item):
            raise IllegalAction(f"Cannot complete craft: {selection.item.name}")
        for component in ingredients:
            game.p1.remove_component(component)
    finally:
        game.shop_craft_component_ingredients.clear()
        for component, previous in overrides:
            if previous is None:
                del component.on_craft
            else:
                component.on_craft = previous
    if metrics is not None:
        metrics["component_picks"] += len(ingredients)
        metrics["crafts_off_rule"] += ingredients != selection.prior


def shrine_options(game):
    shop = game.cur_level.cur_shop
    if shop is None:
        return (), 0, 0
    items = shop.items
    last = max(0, (len(items) - 1) // SHRINE_PAGE_SIZE)
    page = min(last, getattr(shop, "_riftnet_page", 0))
    return items[page * SHRINE_PAGE_SIZE:(page + 1) * SHRINE_PAGE_SIZE], page, last


def shrine_under_player(game, engine):
    player = game.p1
    prop = game.cur_level.tiles[player.x][player.y].prop
    return prop if isinstance(prop, engine.Level.Shop) else None


def shrine_slots(game, engine):
    if game.cur_level.cur_shop:
        options, page, last = shrine_options(game)
        slots = [SHRINE_OFFSET + index for index, item in enumerate(options) if game.can_shop(item)]
        slots.append(action_slot(Action("shrine_back")))
        if page:
            slots.append(action_slot(Action("shrine_prev")))
        if page < last:
            slots.append(action_slot(Action("shrine_next")))
        return tuple(slots)
    if not game.deploying and shrine_under_player(game, engine):
        return (action_slot(Action("shrine_open")),)
    return ()


def buy_bonus(game, action):
    kind = {"bonus_spell": "buy_spell", "bonus_upgrade": "buy_upgrade"}[action.kind]
    item = shop_item(game, Action(kind, x=action.x, spell=action.spell))
    if item is None or game.cur_level.cur_shop:
        return False
    xp = game.p1.xp
    try:
        game.p1.xp = max(xp, game.get_upgrade_cost(item))
        return game.try_shop(item)
    finally:
        game.p1.xp = xp


def apply_shrine(game, engine, action):
    shop = game.cur_level.cur_shop
    if action_slot(action) not in shrine_slots(game, engine):
        raise IllegalAction(f"Invalid shrine action: {action}")
    if action.kind == "shrine_open":
        shop = shrine_under_player(game, engine)
        shop.on_player_enter(game.p1)
    elif action.kind in ("shrine_prev", "shrine_next"):
        _, page, _ = shrine_options(game)
        shop._riftnet_page = page + (1 if action.kind == "shrine_next" else -1)
        return
    elif action.kind == "shrine_back":
        if getattr(shop, "stage", 1) > 1:
            shop.regress_stage(game.p1)
        else:
            close_shop(game)
    else:
        options, _, _ = shrine_options(game)
        item = options[action.x]
        if getattr(shop, "stage", 0) < getattr(shop, "stages", 0):
            shop.progress_stage(item)
        else:
            game.try_shop(item)
            # The GUI closes its purchase prompt through its normal back action.
            if game.cur_level.cur_shop and getattr(shop, "stage", 1) > 1:
                shop.regress_stage(game.p1)
            else:
                close_shop(game)
    shop._riftnet_page = 0


def _can_reach_tile(level, player, start: tuple[int, int], target: tuple[int, int],
                    blocked: set[tuple[int, int]]) -> bool:
    if start == target:
        return True
    width, height = level.width, level.height
    flying = bool(getattr(player, "flying", False))
    walkable = None if flying else terrain_grids(level)[0]
    seen = {start}
    stack = [start]
    while stack:
        cx, cy = stack.pop()
        for dx, dy in MOVES:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            pos = (nx, ny)
            if pos == target:
                return True
            if pos in seen or pos in blocked:
                continue
            if flying:
                if not level.can_stand(nx, ny, player, check_unit=False):
                    continue
            elif not walkable[ny, nx]:
                continue
            seen.add(pos)
            stack.append(pos)
    return False


def legal_actions(game, engine: Engine, *, allow_abort=True, shopping=False, choosing_rift=False,
                  chosen_rift=None, shop_slots=None) -> tuple[int, ...]:
    if shopping:
        if game.deploying or game.cur_level.cur_shop or game.gameover or game.victory:
            return ()
        if shop_slots is None:
            shop_slots = (slot for slot, item in shop_items(game) if game.can_shop(item))
        return (*shop_slots, SHOP_DONE)
    if choosing_rift:
        return tuple(action_slot(Action("choose_rift", x, y)) for x, y in open_rifts(game, engine))
    slots = _legal_actions(game, engine, allow_abort=allow_abort, vectorized=True)
    if chosen_rift is None or game.deploying:
        return slots
    blocked = set(open_rifts(game, engine)) - {chosen_rift}
    if not blocked:
        return slots
    x, y = game.p1.x, game.p1.y
    hits_blocked = any(
        (slot < PASS_SLOT and (x + MOVES[slot][0], y + MOVES[slot][1]) in blocked)
        or (CAST_OFFSET <= slot < DEPLOY_OFFSET
            and ((slot - CAST_OFFSET) % LEVEL_SIZE, (slot - CAST_OFFSET) % TILES // LEVEL_SIZE) in blocked)
        for slot in slots
    )
    if not hits_blocked:
        return slots
    level = game.cur_level
    if (not _can_reach_tile(level, game.p1, (x, y), chosen_rift, blocked)
            and _can_reach_tile(level, game.p1, (x, y), chosen_rift, set())):
        return slots
    return tuple(slot for slot in slots if
                 (slot >= PASS_SLOT or (x + MOVES[slot][0], y + MOVES[slot][1]) not in blocked)
                 and (slot < CAST_OFFSET or slot >= DEPLOY_OFFSET
                      or ((slot - CAST_OFFSET) % LEVEL_SIZE, (slot - CAST_OFFSET) % TILES // LEVEL_SIZE)
                      not in blocked))


def _legal_actions(game, engine, *, allow_abort=True, vectorized=False):
    if game.gameover or game.victory or not game.is_awaiting_input():
        return ()
    player = game.p1
    if game.deploying:
        level = game.next_level
        tiles = tuple(action_slot(Action("deploy", x, y))
                      for y in range(level.height) for x in range(level.width)
                      if level.can_stand(x, y, player))
        return (*tiles, ABORT_DEPLOY) if allow_abort else tiles

    moves = [slot for slot, (dx, dy) in enumerate(MOVES) if _can_move(game, engine, dx, dy)]
    targets = []
    level = game.cur_level
    base_can_cast = engine.Level.Spell.can_cast
    geometry = None
    occupied = None
    for index, spell in enumerate(player.spells[:MAX_SPELLS]):
        if not spell.can_pay_costs():
            continue
        base = CAST_OFFSET + index * TILES
        if (vectorized and getattr(spell.can_cast, "__func__", None) is base_can_cast
                and spell.caster is player and player.level is level
                and level.width == level.height == LEVEL_SIZE
                and 0 <= player.x < LEVEL_SIZE and 0 <= player.y < LEVEL_SIZE):
            if geometry is None:
                dx, dy = abs(_X - player.x), abs(_Y - player.y)
                near = np.maximum(dx, dy) <= 1 + player.radius
                geometry = dx, dy, dx * dx + dy * dy, near
            if occupied is None and (not spell.can_target_empty or spell.must_target_empty):
                occupied = np.fromiter(
                    (bool(tile.unit) for column in level.tiles for tile in column),
                    dtype=bool, count=TILES,
                ).reshape(LEVEL_SIZE, LEVEL_SIZE).T
            targets.extend((base + _cast_targets(spell, level, player, geometry, occupied)).tolist())
            continue
        x0, x1, y0, y1 = 0, level.width - 1, 0, level.height - 1
        if type(spell).can_cast is base_can_cast:
            # Spell.can_cast rejects |dx| or |dy| beyond the range before anything else that could
            # accept the tile, so scanning the range box gives the same targets.
            reach = 1 + player.radius if spell.melee else math.floor(spell.get_stat("range"))
            x0, x1 = max(x0, player.x - reach), min(x1, player.x + reach)
            y0, y1 = max(y0, player.y - reach), min(y1, player.y + reach)
        can_cast = spell.can_cast
        targets += [base + y * LEVEL_SIZE + x
                    for y in range(y0, y1 + 1) for x in range(x0, x1 + 1) if can_cast(x, y)]
    return (*moves, PASS_SLOT, *targets)


def _cast_targets(spell, level, player, geometry, occupied):
    dx, dy, distance_squared, near = geometry
    if spell.melee:
        valid = near.copy()
    else:
        reach = spell.get_stat("range")
        valid = (dx <= reach) & (dy <= reach) & (distance_squared <= reach * reach)
    x, y = player.x, player.y
    if not spell.can_target_self:
        valid[y, x] = False
    if player.is_blind():
        valid &= near
    if spell.must_target_walkable:
        valid &= terrain_grids(level)[0]
    if not spell.can_target_empty:
        valid &= occupied
    if spell.must_target_empty:
        valid &= ~occupied
    if spell.get_stat("requires_los"):
        light_walls = spell.cast_on_walls
        if not light_walls:
            transparent = terrain_grids(level)[1]
            if not transparent[y, x]:
                return np.empty(0, dtype=np.intp)
            valid &= transparent
        if valid.any():
            fov = level.get_fov_map(x, y, light_walls)
            # The engine accepts LOS in either direction.
            for row, col in zip(*np.nonzero(valid & ~fov)):
                valid[row, col] = level.can_see(x, y, int(col), int(row), light_walls=light_walls)
    return np.flatnonzero(valid)


def _can_move(game, engine: Engine, dx: int, dy: int) -> bool:
    player, level = game.p1, game.cur_level
    if player.is_stunned() or player.stationary:
        return False
    x, y = player.x + dx, player.y + dy
    blocker = level.get_unit_at(x, y)
    melee = player.melee_spell
    if blocker and melee and engine.Level.are_hostile(player, blocker):
        return melee.can_pay_costs() and melee.can_cast(x, y)
    return level.can_move(player, x, y)


def submit(game, engine: Engine, action: Action, *, _skip_deploy_gc=False, shop_anytime=False,
           craft_choice=False, craft_metrics=None) -> None:
    if action.kind in BONUS_ACTIONS:
        if not buy_bonus(game, action):
            raise IllegalAction(f"Invalid bonus purchase: {action}")
        return
    action_slot(action)
    if game.gameover or game.victory or not game.is_awaiting_input():
        raise IllegalAction("The game is not waiting for a decision.")
    if action.kind in SHRINE_ACTIONS:
        apply_shrine(game, engine, action)
        return
    selection = getattr(game, "_riftnet_craft", None) if craft_choice else None
    if selection is not None:
        if action.kind == "craft_cancel":
            game._riftnet_craft = None
            if craft_metrics is not None:
                craft_metrics["craft_cancels"] += 1
        elif action.kind == "component_pick":
            selection.pick(action.x)
            if not selection.remaining:
                complete_craft(game, selection, craft_metrics)
                game._riftnet_craft = None
        else:
            raise IllegalAction("Finish or cancel the current craft first.")
        return
    if action.kind == "reroll_rifts":
        if not can_reroll_rifts(game):
            raise IllegalAction("Rifts cannot be rerolled at this decision.")
        game.try_reroll_rifts()
        return
    x, y = action.x, action.y
    if action.kind == "choose_rift" and not game.deploying and game.level_cleared and (x, y) in open_rifts(game, engine):
        return
    if action.kind in SHOP_ACTIONS and (shop_anytime or not game.deploying) and not game.cur_level.cur_shop:
        if action.kind == "shop_done":
            return
        item = shop_item(game, action)
        if item is not None and game.can_shop(item):
            if action.kind == "craft":
                if craft_choice:
                    selection = CraftSelection(game, engine, item)
                    if selection.remaining:
                        game._riftnet_craft = selection
                    else:
                        complete_craft(game, selection, craft_metrics)
                    return
                ingredients = craft_components(game, engine, item)
                if ingredients is None:
                    raise IllegalAction(f"No component selection for {item.name}.")
                game.shop_craft_component_ingredients = ingredients.copy()
            if game.try_shop(item):
                if action.kind == "craft":
                    for ingredient in ingredients:
                        game.p1.remove_component(ingredient)
                return
    accepted = False
    if game.deploying:
        if action.kind == "abort_deploy":
            game.try_abort_deploy()
            accepted = True
        elif action.kind == "deploy" and game.next_level.can_stand(x, y, game.p1):
            if _skip_deploy_gc:
                # Deployment explicitly collects the retired realm. Let automatic GC reclaim it.
                collect = gc.collect
                try:
                    gc.collect = lambda: 0
                    accepted = game.try_deploy(x, y)
                finally:
                    gc.collect = collect
            else:
                accepted = game.try_deploy(x, y)
    elif action.kind == "pass":
        game.try_pass()
        accepted = True
    elif action.kind == "move" and _can_move(game, engine, x, y):
        accepted = game.try_move(x, y)
    elif action.kind == "cast":
        spell = spell_at(game, action.spell)
        if spell is not None and spell.can_pay_costs():
            accepted = game.try_cast(spell, x, y)
    if not accepted:
        raise IllegalAction(f"Engine rejected {action} on realm {game.level_num}, turn {game.cur_level.turn_no}.")


SUMMONER_BUILD = ("Wolf", "Death Bolt", "Giant Bear", "Earthen Sentinel", "Spider Queen",
                  "Storm Drake", "Fire Drake", "Call Seraph", "Flesh Fiend")


# Bought in this order after the starting spell; chosen for charges, damage and one heal.
FIXED_BUILD = ("Poison Sting", "Death Bolt", "Melt", "Thunder Strike", "Healing Light", "Silver Spear",
               "Seal Fate", "Void Beam", "Volcanic Eruption")


def spend_sp(game, engine: Engine, build: tuple[str, ...] = FIXED_BUILD, *, observe=None) -> list[str]:
    """Fixed growth rule: buy `build` in order, then the cheapest upgrade of an owned spell."""
    bought = []
    if game.cur_level.cur_shop:
        return bought
    owned = {spell.name for spell in game.p1.spells}
    while True:
        wanted = next((name for name in build if name not in owned), None)
        if wanted is not None:
            # Match the last entry, as the catalog dict did if names were duplicated.
            candidate = next((spell for spell in reversed(game.all_player_spells)
                              if spell.name == wanted), None)
            if candidate is None:
                raise EngineError(f"{wanted} is not in this build's spell catalog.")
            affordable = game.can_shop(candidate)
            finish = observe("buy_spell" if affordable else "done", candidate if affordable else None) if observe else None
            purchased = affordable and game.try_shop(candidate)
            if finish:
                finish()
            if not purchased:
                return bought  # save up rather than skip ahead
            owned.add(wanted)
            bought.append(wanted)
            continue
        options = [(upgrade.level, index, upgrade) for index, spell in enumerate(game.p1.spells)
                   for upgrade in spell.spell_upgrades if game.can_shop(upgrade)]
        if not options:
            return bought
        _, _, upgrade = min(options, key=lambda option: option[:2])
        finish = observe("buy_upgrade", upgrade) if observe else None
        purchased = game.try_shop(upgrade)
        if finish:
            finish()
        if not purchased:
            return bought
        bought.append(f"{upgrade.prereq.name}: {upgrade.name}")


def close_shop(game) -> bool:
    """Leave a shrine menu opened by stepping on it without buying anything."""
    level = game.cur_level
    if not level.cur_shop:
        return False
    level.act_shop(game.p1, None)
    return True


class HeadlessSession:
    def __init__(self, installation: Installation, *, pin_unit_hashes=False):
        self.installation = installation
        self._unit_hash_counter = count() if pin_unit_hashes else None
        self._workspace = TemporaryDirectory(prefix="riftnet-")
        self._rng = random.Random(0).getstate()
        self.game = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self) -> None:
        self.game = None
        self._workspace.cleanup()

    @contextmanager
    def scope(self):
        # The engine uses module-level RNG, imports and paths relative to cwd.
        with _lock:
            cwd, rng = os.getcwd(), random.getstate()
            bytecode = sys.dont_write_bytecode
            path = str(self.installation.path)
            os.chdir(self._workspace.name)
            random.setstate(self._rng)
            sys.path.insert(0, path)
            sys.dont_write_bytecode = True
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=FutureWarning, module=r"Level$")
                    warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"Level$")
                    if self._unit_hash_counter is None:
                        yield
                    else:
                        with unit_hash_scope(self._unit_hash_counter):
                            yield
            finally:
                self._rng = random.getstate()
                random.setstate(rng)
                sys.dont_write_bytecode = bytecode
                sys.path.remove(path)
                os.chdir(cwd)

    def reset(self, seed: int, *, start_spell=None, seed_mode=None) -> None:
        if self._unit_hash_counter is not None:
            self._unit_hash_counter = count()
        with self.scope():
            self.engine = _load_engine(self.installation)
            if self._unit_hash_counter is not None:
                install_unit_hashes(self.engine.Level.Unit)
            self.engine.Level.set_visual_mode(True)
            if seed_mode is None:
                self.game = self.engine.Game(seed=seed, save_enabled=False)
            else:
                from .seed_mode import load_seed_mode

                self.game = load_seed_mode().start_seeded_game(seed_mode)
            self.game.autosave_enabled = False
            self._settle()
            name = start_spell(self.game) if callable(start_spell) else start_spell
            self.starting_spell = buy_starting_spell(self.game, self.engine, name)

    def slots(self, *, allow_abort: bool = False) -> tuple[int, ...]:
        with self.scope():
            return legal_actions(self.game, self.engine, allow_abort=allow_abort)

    def step(self, action: Action) -> None:
        with self.scope():
            self._step(action)

    def _step(self, action: Action, *, shop_anytime=False, craft_choice=False, craft_metrics=None) -> None:
        submit(self.game, self.engine, action, _skip_deploy_gc=True, shop_anytime=shop_anytime,
               craft_choice=craft_choice, craft_metrics=craft_metrics)
        self._settle()

    def manage(self, build: tuple[str, ...] = FIXED_BUILD) -> list[str]:
        """Close any open shrine menu and apply the fixed SP rule; returns the purchases."""
        with self.scope():
            return self._manage(build)

    def _manage(self, build: tuple[str, ...], *, observe=None) -> list[str]:
        close_shop(self.game)
        return spend_sp(self.game, self.engine, build, observe=observe)

    def _settle(self) -> None:
        for _ in range(MAX_ADVANCES):
            if at_boundary(self.game):
                self._check_size()
                return
            self.game.advance()
        if at_boundary(self.game):
            self._check_size()
            return
        raise EngineError("Game.advance did not reach an input or terminal boundary.")

    def _check_size(self) -> None:
        level = self.game.next_level if self.game.deploying else self.game.cur_level
        if level.width != LEVEL_SIZE or level.height != LEVEL_SIZE:
            raise EngineError(f"Unsupported board dimensions: {level.width} × {level.height}")
