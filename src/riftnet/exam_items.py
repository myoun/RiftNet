"""Item catalog, legal interventions, and engine event attribution for the exam."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math

from .adapter import Action, buy_bonus, indexed_catalog, spell_at


@dataclass(frozen=True)
class Item:
    kind: str
    name: str
    tags: tuple[str, ...]
    cost: int | None = None
    spell: str | None = None
    slot: str | None = None
    tier: int | None = None

    @property
    def id(self):
        return ":".join(part for part in (self.kind, self.spell, self.name) if part is not None)

    @property
    def tracked_spell(self):
        return self.name if self.kind == "spell" else self.spell


def catalog(game):
    def tags(obj):
        return tuple(sorted(tag.name for tag in obj.tags))

    for spell in game.all_player_spells:
        yield Item("spell", spell.name, tags(spell), game.get_upgrade_cost(spell))
        for upgrade in spell.spell_upgrades:
            yield Item("upgrade", upgrade.name, tuple(sorted(set(tags(upgrade)) | set(tags(spell)))),
                       game.get_upgrade_cost(upgrade), spell=spell.name)
    for equipment in game.all_player_items:
        yield Item("equipment", equipment.name, tags(equipment), slot=equipment.get_slot_name(),
                   tier=sum(amount for _, amount in equipment.recipe))


def matches(item, filters):
    for pattern in filters:
        key, sep, value = pattern.casefold().partition(":")
        if not sep:
            key, value = "name", key
        if key == "name":
            match = value in item.name.casefold() or value in (item.spell or "").casefold()
        elif key == "tag":
            match = any(value == tag.casefold() for tag in item.tags)
        elif key in ("cost", "tier"):
            match = getattr(item, key) == int(value)
        elif key == "slot":
            match = value == (item.slot or "").casefold()
        else:
            raise ValueError(f"Unknown item filter: {key}")
        if not match:
            return False
    return True


def _add_spell(game, name, *, allow_owned):
    player = game.p1
    index = next((i for i, spell in enumerate(player.spells) if spell.name == name), None)
    if index is not None:
        return (index, None) if allow_owned else (None, "already_owned")
    if game.player_spell_limit_reached():
        return None, "spell_limit"
    found = next((i for i, spell in indexed_catalog(game) if spell.name == name), None)
    if found is None:
        return None, "unavailable_in_catalog"
    if not buy_bonus(game, Action("bonus_spell", spell=found)):
        return None, "engine_rejected"
    return next(i for i, spell in enumerate(player.spells) if spell.name == name), None


def add_base(game, item):
    _, reason = _add_spell(game, item.spell, allow_owned=True)
    return reason


def add_item(game, item, events=None):
    """Return a skip reason, or None after the regular engine acquisition succeeds."""
    if game.cur_level.cur_shop or game.deploying:
        return "special_phase"
    if item.kind == "spell":
        return _add_spell(game, item.name, allow_owned=False)[1]
    if item.kind == "upgrade":
        index, reason = _add_spell(game, item.spell, allow_owned=True)
        if reason:
            return reason
        spell = game.p1.spells[index]
        found = next(((i, upgrade) for i, upgrade in enumerate(spell.spell_upgrades)
                      if upgrade.name == item.name), None)
        if found is None:
            return "unavailable_in_catalog"
        upgrade_index, upgrade = found
        if game.has_upgrade(upgrade):
            return "already_owned"
        if game.spell_is_upgraded(spell):
            return "upgrade_limit"
        return None if buy_bonus(game, Action("bonus_upgrade", spell=index, x=upgrade_index)) else "engine_rejected"

    from Level import Tags

    template = next((obj for _, obj in indexed_catalog(game, equipment=True) if obj.name == item.name), None)
    if template is None:
        return "unavailable_in_catalog"
    if template.unique and game.p1.has_equipment(template):
        return "already_owned"
    # Substitute a recipe budget for the engine's craft gate. Equipping a neutral clone
    # avoids changing the player's real inventory or applying any component effects.
    tags = {Tags.Any: 1 + item.tier}
    for tag, amount in template.recipe:
        tags[tag] = tags.get(tag, 0) + amount
    if not game.can_craft_equipment(template, tags):
        return "spell_limit" if game.player_spell_limit_reached() else "engine_rejected"
    equipment = template.clone()
    equipment.on_pre_craft(game.p1)
    if events:
        events.watch_equipment(equipment, before_equip=True)
    game.p1.equip(equipment)
    return None


class ExamEvents:
    def __init__(self, env, spells, equipment):
        self.env = env
        self.player = env.session.game.p1
        self.Level = env.session.engine.Level
        self.spells = spells
        self.equipment = equipment
        self.watched = set()
        self.equipment_spells = {}
        self.hook_sources = []
        self.reset_realm()
        self.handlers = {
            self.Level.EventOnSpellCast: self.on_cast,
            self.Level.EventOnDamaged: self.on_damage,
            self.Level.EventOnDeath: self.on_death,
            self.Level.EventOnShieldRemoved: self.on_shield,
            self.Level.EventOnBuffAttemptApply: self.on_buff_attempt,
            self.Level.EventOnBuffApply: self.on_buff,
            self.Level.EventOnUnitAdded: self.on_unit,
            self.Level.EventOnMoved: self.on_move,
        }
        if equipment:
            self.handlers.update({self.Level.EventOnHealed: self.on_heal,
                                  self.Level.EventOnPreDamaged: self.on_pre_damage})

    def reset_realm(self):
        self.metrics = defaultdict(Counter)
        self.effects = defaultdict(Counter)
        self.origins = {}
        self.last_cast = {}
        self.hits = set()
        self.hostile_before_buff = {}
        self.manual = None

    def listen(self, level):
        self.level = level
        for event, handler in self.handlers.items():
            level.event_manager.register_global_trigger(event, handler)

    def stop(self):
        for event, handler in self.handlers.items():
            self.level.event_manager.unregister_global_trigger(event, handler)

    def mark_decision(self, action, opportunities):
        game = self.env.session.game
        for index in opportunities:
            spell = game.p1.spells[index]
            if spell.name in self.spells:
                self.metrics["spell", spell.name]["opportunities"] += 1
        self.manual = spell_at(game, action.spell) if action.kind == "cast" else None

    def origin(self, obj):
        pending, seen = [obj], set()
        while pending:
            obj = pending.pop()
            identity = id(obj)
            if obj is None or obj is self.player or identity in seen:
                continue
            seen.add(identity)
            if obj in self.origins:
                return self.origins[obj]
            if obj in self.equipment_spells:
                return self.equipment_spells[obj]
            if isinstance(obj, self.Level.Equipment) and obj in self.watched:
                return ("equipment", obj.name), None
            if (isinstance(obj, self.Level.Spell) and obj.name in self.spells
                    and (obj.owner is self.player or obj.caster is self.player)):
                return ("spell", obj.name), self.last_cast.get(obj)
            pending.extend(getattr(obj, attr, None) for attr in ("caster", "owner", "prereq", "source"))
        return None

    def context(self):
        if self.hook_sources:
            return ("equipment", self.hook_sources[-1].name), None
        context = self.level.current_cast_context
        return self.origin(context.spell) if context else None

    def affect(self, unit, origin, event, damage=0, *, was_hostile=False):
        if origin is None:
            return
        key, cast = origin
        if key[0] == "equipment":
            self.effects[key[1]][event] += 1
        if not (was_hostile or self.Level.are_hostile(self.player, unit)):
            return
        item = self.metrics[key]
        item["damage"] += damage
        if event == "death":
            item["kills"] += 1
        if cast is not None and cast not in self.hits:
            self.hits.add(cast)
            item["hits"] += 1

    def on_cast(self, evt):
        if evt.spell is self.manual and evt.caster is self.player and evt.pay_costs:
            self.manual = None
            if evt.spell.name in self.spells:
                key = "spell", evt.spell.name
                self.metrics[key]["casts"] += 1
                self.last_cast[evt.spell] = (key, self.metrics[key]["casts"])
        if self.hook_sources and self.origin(evt.spell) is None:
            self.origins[evt.spell] = self.context()
        if self.watched and evt.caster is self.player:
            for item in self.watched:
                if item.applied and _cast_benefits(item, evt.spell):
                    self.effects[item.name]["passive_cast"] += 1

    def on_damage(self, evt):
        self.affect(evt.unit, self.origin(evt.source), "damage", evt.damage)

    def on_death(self, evt):
        origin = self.origin(evt.damage_event.source) if evt.damage_event else self.context()
        self.affect(evt.unit, origin, "death")

    def on_shield(self, evt):
        self.affect(evt.unit, self.origin(evt.source), "shield")

    def on_buff_attempt(self, evt):
        origin = self.origin(getattr(evt.buff, "source", None)) or self.context()
        if origin:
            self.hostile_before_buff[evt.buff] = self.Level.are_hostile(self.player, evt.unit)

    def on_buff(self, evt):
        if (evt.unit is self.player and isinstance(evt.buff, self.Level.Equipment)
                and evt.buff.name in self.equipment and evt.buff not in self.watched):
            self.watch_equipment(evt.buff, suppress_equip_flash=evt.buff in self.player.equipment)
        origin = self.origin(getattr(evt.buff, "source", None)) or self.context()
        if origin and evt.buff not in self.watched:
            self.origins[evt.buff] = origin
            self.affect(evt.unit, origin, "buff", was_hostile=self.hostile_before_buff.pop(evt.buff, False))

    def on_unit(self, evt):
        if evt.unit is self.player:
            return
        origin = self.origin(evt.unit) or self.context()
        if origin:
            self.origins[evt.unit] = origin
            if origin[0][0] == "equipment":
                self.effects[origin[0][1]]["summon"] += 1

    def on_move(self, evt):
        self.affect(evt.unit, self.context(), "move")

    def on_heal(self, evt):
        self.affect(evt.unit, self.origin(evt.source), "heal")

    def on_pre_damage(self, evt):
        if evt.unit is not self.player or evt.damage <= 0:
            return
        resist = self.player.resists[evt.damage_type]
        for item in self.watched:
            bonus = item.resists.get(evt.damage_type, 0)
            if item.applied and bonus and math.ceil(evt.damage * (100 - min(resist - bonus, 100)) / 100) != evt.unresisted_damage:
                self.effects[item.name]["passive_resist"] += 1

    def watch_equipment(self, item, *, before_equip=False, suppress_equip_flash=False):
        self.watched.add(item)
        flash = item.do_ui_flash
        equip_flash = before_equip or suppress_equip_flash

        def on_flash(*args, **kwargs):
            nonlocal equip_flash
            if equip_flash and item not in self.hook_sources:
                equip_flash = False
            else:
                self.effects[item.name]["flash"] += 1
            return flash(*args, **kwargs)

        item.do_ui_flash = on_flash
        if before_equip:
            for mapping in (item.owner_triggers, item.global_triggers):
                for event, callback in mapping.items():
                    mapping[event] = self._watch_hook(item, callback)
        for hook in ("on_equip", "on_advance"):
            if getattr(type(item), hook) is not getattr(self.Level.Equipment, hook):
                setattr(item, hook, self._watch_hook(item, getattr(item, hook)))

    def _watch_hook(self, item, callback):
        def state(unit):
            return (unit.cur_hp, unit.max_hp, unit.shields, unit.team, unit.x, unit.y, len(unit.buffs),
                    tuple((spell, spell.cur_charges) for spell in unit.spells))

        def observed(*args, **kwargs):
            unit = getattr(args[0], "unit", None) if args else None
            owner_before = state(self.player)
            before = state(unit) if unit is not None and unit is not self.player else None
            self.hook_sources.append(item)
            try:
                return callback(*args, **kwargs)
            finally:
                self.hook_sources.pop()
                owner_after = state(self.player)
                if owner_before != owner_after or (before is not None and before != state(unit)):
                    self.effects[item.name]["state_change"] += 1
                for spell in dict(owner_after[-1]).keys() - dict(owner_before[-1]).keys():
                    self.equipment_spells[spell] = (("equipment", item.name), None)

        return observed


def _cast_benefits(item, spell):
    bonuses = (item.global_bonuses, item.global_bonuses_pct,
               item.spell_bonuses.get(type(spell), {}), item.spell_bonuses_pct.get(type(spell), {}),
               *(item.tag_bonuses.get(tag, {}) for tag in spell.tags),
               *(item.tag_bonuses_pct.get(tag, {}) for tag in spell.tags))
    return any(value and hasattr(spell, stat) for mapping in bonuses for stat, value in mapping.items())
