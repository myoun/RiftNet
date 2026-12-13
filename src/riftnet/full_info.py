"""Optional observation fields based on board, HUD and examine data."""

from collections import Counter
import random
from weakref import WeakKeyDictionary
from functools import lru_cache
import math
import zlib

from gymnasium import spaces
import numpy as np

from .adapter import AUTOMATIC_SHRINES, COMPONENT_SLOTS, component_requirements, craft_components, LEVEL_SIZE, MAX_SPELLS, SHRINE_PAGE_SIZE, shrine_options
from .tactical import OVERLAY_CHANNELS

ID_BUCKETS = 2048
ABILITY_SLOTS = 4
BUFF_SLOTS = 8
INVENTORY_SLOTS = 48
UPGRADE_SLOTS = 6
STATUS = (
    ("poison", "venom"), ("burn", "ignite"), ("frozen", "freeze"),
    ("stun", "daze"), ("petrif", "glassif"), ("blind",), ("berserk",),
    ("fear",), ("charm", "dominat", "mindcontrol", "conversion"),
    ("slow",), ("lifedrain", "bleed", "necrosis", "damageovertime"),
    ("shield", "ward", "protection", "armor", "defense"), ("regen",),
    ("vulnerab", "weakness", "amplif", "curseof", "conductance"),
    ("invisib", "stealth"),
)
TAGS = tuple(("Arcane Blood Chaos Conjuration Dark Dragon Enchantment Eye Fire Holy Ice Lightning "
              "Metallic Nature Orb Ritual Slime Sorcery Translocation Word Poison Physical "
              "Heal Living Undead Demon Construct Elemental Glass Water Spider Acid Tongue Shield Consumable Any").split())
ABILITY_FEATURES = ("range", "damage", "radius", "cooldown", "remaining", "melee", "ranged", "summon",
                    "summon_count", "requires_los", "quick_cast", "hp_cost", "charges", "max_charges",
                    "level", "must_target_empty", "can_target_empty", "self_target")
ABILITY_SIZE = len(ABILITY_FEATURES) + 2 * len(TAGS)
UNIT_SIZE = 9 + 2 * len(TAGS)
SPATIAL_FIELDS = {
    "unit_detail": UNIT_SIZE,
    "status": len(STATUS) * 2,
    "buff_detail": BUFF_SLOTS * 4,
    "abilities": ABILITY_SLOTS * ABILITY_SIZE,
    "clouds": 2,
}
SPATIAL_IDS = {"detail_ids": 3, "buff_ids": BUFF_SLOTS, "ability_ids": ABILITY_SLOTS,
               "summon_ids": ABILITY_SLOTS}
GLOBAL_FIELDS = {"player_detail": UNIT_SIZE + len(STATUS) * 2 + BUFF_SLOTS * 4 + 2,
                 "inventory": INVENTORY_SLOTS * 2, "component_tags": len(TAGS)}
GLOBAL_IDS = {"player_buff_ids": BUFF_SLOTS, "inventory_ids": INVENTORY_SLOTS}


def full_info_space():
    board = (LEVEL_SIZE, LEVEL_SIZE)
    return {
        **{key: spaces.Box(-1, 1, (size, *board), np.float16) for key, size in SPATIAL_FIELDS.items()},
        **{key: spaces.Box(0, ID_BUCKETS - 1, (size, *board), np.int16) for key, size in SPATIAL_IDS.items()},
        **{key: spaces.Box(-1, 1, (size,), np.float32) for key, size in GLOBAL_FIELDS.items()},
        **{key: spaces.Box(0, ID_BUCKETS - 1, (size,), np.int16) for key, size in GLOBAL_IDS.items()},
        "tactical": spaces.Box(0, 1, (len(OVERLAY_CHANNELS), *board), np.float16),
        "spell_detail": spaces.Box(0, 1, (MAX_SPELLS, ABILITY_SIZE), np.float32),
        "spell_upgrades": spaces.Box(0, ID_BUCKETS - 1, (MAX_SPELLS, UPGRADE_SLOTS), np.int16),
    }


def fraction(value, maximum):
    return min(1., max(0., (value or 0) / maximum))


_LOG_MAX = {maximum: math.log1p(maximum) for maximum in (1000, 20000)}


def log_fraction(value, maximum):
    return min(1., math.log1p(max(0, value or 0)) / _LOG_MAX[maximum])


@lru_cache(maxsize=8192)
def identity(name):
    return 1 + zlib.crc32(name.encode("utf-8")) % (ID_BUCKETS - 1)


def object_id(obj):
    return identity(str(getattr(obj, "name", None) or type(obj).__name__)) if obj is not None else 0


@lru_cache(maxsize=2048)
def status_indices(kind, name):
    name = (kind + name).lower().replace(" ", "")
    return tuple(index * 2 for index, aliases in enumerate(STATUS) if any(alias in name for alias in aliases))


def tag_channels(tags, indices, dest):
    for tag in tags:
        index = indices.get(tag)
        if index is not None:
            dest[index] = 1


@lru_cache(maxsize=4)
def tag_indices(tags):
    return {tag: index for index, name in enumerate(TAGS) if (tag := getattr(tags, name, None)) is not None}


def unit_info(unit, indices):
    traits = np.zeros(UNIT_SIZE, dtype=np.float32)
    traits[:9] = (log_fraction(unit.max_hp, 20000), log_fraction(unit.cur_hp, 20000),
                  fraction(unit.shields, 20), bool(unit.flying), bool(unit.stationary),
                  bool(unit.burrowing), bool(unit.is_lair), bool(unit.is_boss), fraction(unit.turns_to_death, 100))
    tag_channels(unit.tags, indices, traits[9:])
    for tag, value in unit.resists.items():
        index = indices.get(tag)
        if index is not None:
            traits[9 + len(TAGS) + index] = min(1., max(-1., value / 100))
    return traits


def statuses(unit):
    if not unit.buffs:
        return _EMPTY_STATUS
    known = np.zeros(len(STATUS) * 2, dtype=np.float32)
    details = np.zeros((BUFF_SLOTS, 4), dtype=np.float32)
    ids = np.zeros(BUFF_SLOTS, dtype=np.int16)
    counts = Counter(str(buff.name) for buff in unit.buffs)
    slots = {}
    for buff in unit.buffs:
        name = str(buff.name)
        duration = fraction(buff.turns_left, 30)
        for index in status_indices(type(buff).__name__, name):
            known[index] = max(known[index], duration)
            known[index + 1] = min(1., known[index + 1] + 0.125)
        slot = slots.setdefault(name, len(slots))
        if slot < BUFF_SLOTS:
            ids[slot] = object_id(buff)
            # Duration zero with a positive count represents an indefinite effect.
            details[slot] = (max(details[slot, 0], duration), fraction(counts[name], 8),
                             fraction(getattr(buff, "damage", 0), 100), fraction(buff.stack_type, 8))
    return known, details.ravel(), ids


_EMPTY_STATUS = (np.zeros(len(STATUS) * 2, dtype=np.float32),
                 np.zeros(BUFF_SLOTS * 4, dtype=np.float32), np.zeros(BUFF_SLOTS, dtype=np.int16))


# Monster stats are largely unchanged between consecutive observations. Include
# mutable base attributes as well as the engine's bonuses version in the key.
_MONSTER_SPELL_CACHE = WeakKeyDictionary()
_SPELL_BASE_FIELDS = ("range", "damage", "radius", "cool_down", "melee", "num_summons",
                      "requires_los", "quick_cast", "hp_cost", "max_charges", "level",
                      "must_target_empty", "can_target_empty", "self_target")
_REMAINING = ABILITY_FEATURES.index("remaining")
_CHARGES = ABILITY_FEATURES.index("charges")


def monster_spell_info(spell, unit, indices, dest):
    caster = spell.caster or unit
    holder = spell.statholder
    if holder and holder is not caster:
        spell_info(spell, unit, indices, dest)
        return
    damage_type = spell.damage_type
    if isinstance(damage_type, (list, set)):
        damage_type = tuple(damage_type)
    key = (id(caster), caster.spell_stat_version, tuple(spell.tags), damage_type,
           has_summon(spell),
           *(getattr(spell, field, None) for field in _SPELL_BASE_FIELDS))
    cached = _MONSTER_SPELL_CACHE.get(spell)
    if cached is not None and cached[0] == key:
        dest[:] = cached[1]
        dest[_REMAINING] = fraction(caster.cool_downs.get(spell, 0), 30)
        dest[_CHARGES] = fraction(spell.cur_charges, 30)
    else:
        spell_info(spell, unit, indices, dest)
        _MONSTER_SPELL_CACHE[spell] = (key, dest.copy())


def has_summon(spell):
    return (bool(getattr(spell, "spawn_func", None) or getattr(spell, "minion", None))
            or "summon" in type(spell).__name__.lower() or hasattr(spell, "minion_health"))


def spell_info(spell, unit, indices, dest):
    caster = spell.caster or unit
    holder = spell.statholder
    stat = spell.get_stat
    if holder and holder is not caster:
        # Match the tooltip, creating a template only once for this read. Its
        # constructor may draw from random even when used for inspection.
        template = holder.get_spell(type(spell))
        if template is None:
            state = random.getstate()
            try:
                template = holder.get_or_make_spell(type(spell))
            finally:
                random.setstate(state)

        def stat(name):
            return holder.get_stat(getattr(template, name, 0), template, name)

    def optional(name):
        return stat(name) if hasattr(spell, name) else 0

    reach = stat("range")
    dest[:len(ABILITY_FEATURES)] = (
        fraction(reach, LEVEL_SIZE), fraction(optional("damage"), 200), fraction(optional("radius"), LEVEL_SIZE),
        fraction(spell.cool_down if holder and holder is not spell.owner else stat("cool_down"), 30),
        fraction(caster.cool_downs.get(spell, 0), 30),
        bool(spell.melee), reach > 1.5 and not spell.melee, has_summon(spell),
        fraction(optional("num_summons"), 20), bool(stat("requires_los")), bool(stat("quick_cast")),
        fraction(stat("hp_cost"), 100), fraction(spell.cur_charges, 30), fraction(stat("max_charges"), 30),
        fraction(spell.level, 9), bool(spell.must_target_empty), bool(spell.can_target_empty),
        bool(spell.self_target),
    )
    types = getattr(spell, "damage_type", ())
    if not isinstance(types, (tuple, list, set)):
        types = (types,)
    offset = len(ABILITY_FEATURES)
    tag_channels(types, indices, dest[offset:])
    tag_channels(spell.tags, indices, dest[offset + len(TAGS):])


_FIELDS = {key: field for key, field in full_info_space().items() if key != "tactical"}


TILE_FIELDS = (*SPATIAL_FIELDS, *SPATIAL_IDS, "tactical")


def observe_full_info(game, level, Level, occupied_tiles, *, tiles_only=False,
                      hidden_upgrades=frozenset(), hidden_equipment=frozenset()):
    result = {key: np.zeros(field.shape, dtype=field.dtype) for key, field in _FIELDS.items()
              if not tiles_only or key in TILE_FIELDS}
    indices = tag_indices(Level.Tags)
    player = game.p1
    for unit in level.units:
        traits = unit_info(unit, indices)
        known, buffs, buff_ids = statuses(unit)
        abilities = np.zeros((ABILITY_SLOTS, ABILITY_SIZE), dtype=np.float16)
        ability_ids = np.zeros(ABILITY_SLOTS, dtype=np.int16)
        summon_ids = np.zeros(ABILITY_SLOTS, dtype=np.int16)
        for slot, spell in enumerate(unit.spells[:ABILITY_SLOTS]):
            monster_spell_info(spell, unit, indices, abilities[slot])
            ability_ids[slot] = object_id(spell)
            example = getattr(spell, "example_monster", None)
            if example is not None:
                summon_ids[slot] = object_id(example)
        unit_id = object_id(unit)
        for x, y in occupied_tiles(level, unit):
            result["unit_detail"][:, y, x] = traits
            if unit.buffs:
                result["status"][:, y, x] = known
                result["buff_detail"][:, y, x] = buffs
                result["buff_ids"][:, y, x] = buff_ids
            result["abilities"][:, y, x] = abilities.ravel()
            result["ability_ids"][:, y, x] = ability_ids
            result["summon_ids"][:, y, x] = summon_ids
            result["detail_ids"][0, y, x] = unit_id

    for prop in level.props:
        x, y = prop.x, prop.y
        if level.tiles[x][y].prop is prop:
            payload = getattr(prop, "component", None) or getattr(prop, "item", None)
            result["detail_ids"][1, y, x] = identity(f"{type(prop).__name__}:{getattr(prop, 'name', '')}:{object_id(payload)}")
    for cloud in level.clouds:
        x, y = cloud.x, cloud.y
        result["detail_ids"][2, y, x] = object_id(cloud)
        result["clouds"][:, y, x] = (fraction(cloud.duration, 30), fraction(getattr(cloud, "damage", 0), 200))

    if tiles_only:
        return result

    known, buffs, result["player_buff_ids"] = statuses(player)
    player_detail = result["player_detail"]
    player_detail[:UNIT_SIZE] = unit_info(player, indices)
    player_detail[UNIT_SIZE:UNIT_SIZE + len(known)] = known
    player_detail[UNIT_SIZE + len(known):-2] = buffs
    player_detail[-2:] = (log_fraction(game.cur_level.turn_no, 1000), bool(player.quick_cast_used))
    for slot, spell in enumerate(player.spells[:MAX_SPELLS]):
        spell_info(spell, player, indices, result["spell_detail"][slot])
        bought = [0 if (spell.name, upgrade.name) in hidden_upgrades else object_id(upgrade)
                  for upgrade in spell.spell_upgrades if game.has_upgrade(upgrade)]
        bought = bought[:UPGRADE_SLOTS]
        result["spell_upgrades"][slot, :len(bought)] = bought

    inventory = result["inventory"].reshape(-1, 2)
    entries = Counter()
    groups = (player.equipment, getattr(player, "items", ()), player.components,
              (buff for buff in player.buffs if isinstance(buff, Level.Upgrade)))
    for kind, group in enumerate(groups, start=1):
        for item in group:
            if kind == 1 and item.name in hidden_equipment:
                item_id = 0
            elif kind == 4:
                prereq = getattr(item, "prereq", None)
                item_id = 0 if prereq is not None and (prereq.name, item.name) in hidden_upgrades else object_id(item)
            else:
                item_id = object_id(item)
            entries[kind, item_id] += getattr(item, "quantity", 1)
    for slot, ((kind, item_id), count) in enumerate(entries.items()):
        if slot >= INVENTORY_SLOTS:
            break
        result["inventory_ids"][slot] = item_id
        inventory[slot] = (kind / 4, fraction(count, 20))
    for tag, count in player.component_tags.items():
        index = indices.get(tag)
        if index is not None:
            result["component_tags"][index] = fraction(count, 20)
    return result


_CRAFT_FIELDS = {
    "craft_ids": (ID_BUCKETS - 1, (COMPONENT_SLOTS + 1,), np.int64),
    "craft_target": (np.inf, (3, len(TAGS)), np.float32),
    "craft_components": (1, (COMPONENT_SLOTS, len(TAGS) + 2), np.float32),
    "craft_prior": (1, (COMPONENT_SLOTS,), np.float32),
}


def craft_space():
    return {key: spaces.Box(0, high, shape, dtype) for key, (high, shape, dtype) in _CRAFT_FIELDS.items()}


def observe_craft(game, engine, *, hidden_equipment=frozenset()):
    result = {key: np.zeros(shape, dtype=dtype) for key, (_, shape, dtype) in _CRAFT_FIELDS.items()}
    ids, target, features = (result[key] for key in ("craft_ids", "craft_target", "craft_components"))
    selection = getattr(game, "_riftnet_craft", None)
    components = game.p1.components
    if len(components) > COMPONENT_SLOTS:
        raise ValueError(f"Craft inventory exceeds {COMPONENT_SLOTS} component slots")
    indices = tag_indices(engine.Level.Tags)
    for i, component in enumerate(components):
        ids[i + 1] = object_id(component)
        tag_channels(component.tags, indices, features[i])
    if selection is not None:
        ids[0] = 0 if selection.item.name in hidden_equipment else object_id(selection.item)
        tag_channels(selection.item.tags, indices, target[0])
        for row, tags in ((target[1], component_requirements(selection.item)),
                          (target[2], selection.remaining)):
            for tag in tags:
                row[indices[tag]] += 1
        features[selection.picked, -2] = 1
        features[selection.legal_slots(), -1] = 1
        prior = craft_components(game, engine, selection.item, remaining=selection.remaining,
                                 picked=selection.picked)
        if prior:
            result["craft_prior"][selection.components.index(prior[0])] = 1
    return result


SHRINE_TILE_FIELDS = 6  # type, remaining uses, and four pre-generated offers
SHRINE_MENU_FIELDS = 4  # type, stage, selected component, remaining uses
SHRINE_ITEM_FIELDS = 3  # item ID, item type, owned spell slot


def shrine_space():
    def ids(shape):
        return spaces.Box(0, ID_BUCKETS - 1, shape, np.int16)

    return {
        "shrine_tiles": ids((SHRINE_TILE_FIELDS, LEVEL_SIZE, LEVEL_SIZE)),
        "shrine_menu": ids((SHRINE_MENU_FIELDS,)),
        "shrine_items": ids((SHRINE_PAGE_SIZE, SHRINE_ITEM_FIELDS)),
    }


def shrine_left(prop):
    return getattr(prop, "max_purchases", 0) - getattr(prop, "purchases", 0)


def shrine_item(item, player, Level):
    kinds = (Level.Spell, Level.Upgrade, Level.Equipment, Level.Buff, Level.Component, Level.Tag)
    kind = next((i for i, cls in enumerate(kinds, 1) if isinstance(item, cls)), 7)
    spell = item if kind == 1 else getattr(item, "prereq", None)
    slot = next((i for i, owned in enumerate(player.spells, 1) if owned is spell), 0)
    return object_id(item), kind, slot


def observe_shrines(game, level, Level):
    tiles = np.zeros((SHRINE_TILE_FIELDS, LEVEL_SIZE, LEVEL_SIZE), np.int16)
    items = np.zeros((SHRINE_PAGE_SIZE, SHRINE_ITEM_FIELDS), np.int16)
    menu = np.zeros(SHRINE_MENU_FIELDS, np.int16)
    shop = game.cur_level.cur_shop
    for prop in level.props:
        if not isinstance(prop, Level.Shop) and type(prop).__name__ not in AUTOMATIC_SHRINES:
            continue
        tile = level.tiles[prop.x][prop.y]
        # The examine target prioritizes creatures and clouds over the prop.
        if tile.cloud or (tile.unit is not None and tile.unit is not game.p1):
            continue
        at = tiles[:, prop.y, prop.x]
        at[:2] = object_id(prop), shrine_left(prop)
        # Generated scrolls, bookshelves, taverns and equipment chests display these on examine.
        if prop.name in ("Scroll of Spells", "Bookshelf", "Tavern", "Equipment Chest"):
            for index, item in enumerate(prop.items[:4], 2):
                at[index] = object_id(item)
    if shop:
        options, _, _ = shrine_options(game)
        menu[:] = object_id(shop), getattr(shop, "stage", 1), object_id(getattr(shop, "selected_component", None)), shrine_left(shop)
        for index, item in enumerate(options):
            items[index] = shrine_item(item, game.p1, Level)
    return {"shrine_tiles": tiles, "shrine_menu": menu, "shrine_items": items}
