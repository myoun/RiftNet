"""Engine-backed tactical overlays on the displayed realm."""

import math
import random

import numpy as np

from .adapter import LEVEL_SIZE, terrain_grids

OVERLAY_CHANNELS = ("threatened", "hostile_count", "max_damage", "player_los")
THREAT_COUNT_SCALE = 20
THREAT_DAMAGE_SCALE = 200
_Y, _X = np.mgrid[:LEVEL_SIZE, :LEVEL_SIZE]
_DISTANCE = np.sqrt(_X * _X + _Y * _Y)


class TacticalOverlay:
    def __init__(self):
        from CommonContent import (DamageAuraBuff, HealAlly, LeapAttack, MonsterLeap, MonsterTeleport,
                                   SimpleBurst, SimpleRangedAttack, SimpleSummon)
        from Monsters import BreathWeapon

        self.ranged = SimpleRangedAttack.can_threaten
        self.aura = DamageAuraBuff.can_threaten
        self.burst = SimpleBurst.can_threaten
        self.burst_impact = SimpleBurst.get_impacted_tiles
        self.breath = BreathWeapon.can_threaten
        self.breath_coverage = BreathWeapon.breath_coverage
        self.leap = LeapAttack.can_threaten
        self.constant = {cls.can_threaten for cls in (HealAlly, MonsterLeap, MonsterTeleport, SimpleSummon)}
        self.level = None
        self.revision = None
        self.terrain = None
        self.footprints = {}
        self.sight = {}

    def observe(self, level, player, Level, revision, *, origin=None):
        terrain = (level.terrain_generation, level.fov)
        if self.level is not level or self.terrain != terrain:
            self.footprints.clear()
            self.sight.clear()
            self.level, self.terrain = level, terrain
            self.revision = None
            self.tiles = {(t.x, t.y) for t in level.iter_tiles() if t.can_walk or t.can_fly}
            self.targetable = np.zeros((LEVEL_SIZE, LEVEL_SIZE), dtype=bool)
            for x, y in self.tiles:
                self.targetable[y, x] = True
        position = origin if origin is not None else (player.x, player.y)
        key = (revision, level.turn_no, position)
        if key != self.revision:
            # Preview predicates may invoke spell helpers. Keep their random draws
            # out of the recorded game and out of the caller's random stream.
            ambient = random.getstate()
            level_rng = level.random.getstate()
            try:
                self.result = self._compute(level, player, Level, position)
            finally:
                random.setstate(ambient)
                level.random.setstate(level_rng)
            self.revision = key
        return self.result.copy()

    def _compute(self, level, player, Level, position):
        output = np.zeros((len(OVERLAY_CHANNELS), LEVEL_SIZE, LEVEL_SIZE), dtype=np.float16)
        threatened, count, damage, sight = output.reshape(len(OVERLAY_CHANNELS), -1)
        sight[:] = self._line_of_sight(level, *position, False).ravel()

        previous, self.footprints = self.footprints, {}
        for unit in level.units:
            if not Level.are_hostile(player, unit):
                continue
            coverage = np.zeros(LEVEL_SIZE ** 2, dtype=np.bool_)
            coverage[unit.y * LEVEL_SIZE + unit.x] = True
            for ability in (*unit.spells, *unit.buffs):
                predicate = ability.can_threaten
                method = predicate.__func__
                if method is Level.Buff.can_threaten:
                    continue
                bounds, signature = self._bounds(ability, method, Level)
                if signature is not None and (cached := previous.get(ability)) is not None and cached[0] == signature:
                    cells = cached[1]
                elif method is self.burst and signature is not None:
                    cells = self._burst_coverage(ability, Level)
                elif (method is self.breath and self.tiles
                      and getattr(ability.breath_coverage, "__func__", None) is self.breath_coverage):
                    cells = self._breath_coverage(ability)
                elif (signature is not None and method in (self.ranged, self.leap, Level.Spell.can_threaten)
                      and type(signature[3]) in (int, float) and signature[3] >= 0
                      and ability.caster.level is level
                      and (not ability.statholder or ability.statholder is ability.caster)):
                    cells = self._direct_coverage(ability, method, signature)
                else:
                    cells = self._coverage(predicate, bounds)
                if signature is not None:
                    self.footprints[ability] = (signature, cells)
                if cells.size:
                    coverage[cells] = True
                    raw_damage = getattr(ability, "damage", 0)
                    if isinstance(raw_damage, (int, float)) and hasattr(ability, "damage"):
                        if isinstance(ability, Level.Spell):
                            raw_damage = ability.get_stat("damage")
                        damage[cells] = np.maximum(damage[cells], min(1., max(0., raw_damage / THREAT_DAMAGE_SCALE)))
            count[coverage] += 1
        threatened[:] = count > 0
        np.minimum(count, THREAT_COUNT_SCALE, out=count)
        count /= THREAT_COUNT_SCALE
        return output

    def _bounds(self, ability, method, Level):
        # Reuse cross-turn footprints only for predicates whose dependencies are
        # known. Leave overrides and occupancy-dependent targeting to the engine.
        if method in self.constant:
            return (), ()
        if method is self.burst and type(ability).get_impacted_tiles is self.burst_impact:
            caster = ability.caster
            signature = (caster.x, caster.y, ability.radius, ability.get_stat("radius"),
                         ability.ignore_walls, ability.get_stat("requires_los"))
            return None, signature
        if method is self.aura:
            owner = ability.owner
            bound = (owner.x, owner.y, math.ceil(ability.radius))
            return bound, (*bound, ability.radius)
        if (method is self.leap and ability.caster.level is self.level
                and type(ability).get_stat is Level.Spell.get_stat
                and (not ability.statholder or ability.statholder is ability.caster)):
            caster = ability.caster
            reach = ability.get_stat("range")
            return None, (caster.x, caster.y, None, reach, ability.get_stat("requires_los"))
        if method not in (self.ranged, Level.Spell.can_threaten):
            return None, None
        caster = ability.caster
        radius = ability.get_stat("radius") if hasattr(ability, "radius") else 0
        if radius:
            if type(ability).can_threaten_corner is Level.Spell.can_threaten_corner:
                return (caster.x, caster.y, math.ceil(ability.range + radius)), None
            return None, None
        reach = ability.get_stat("range")
        requires_los = ability.get_stat("requires_los")
        if method is self.ranged:
            reach += ability.owner.radius
            bound = (caster.x, caster.y, math.ceil(reach))
            return bound, (*bound, reach, requires_los, ability.cast_on_walls)
        if type(ability).can_cast is not Level.Spell.can_cast:
            return None, None
        reach = 1 + caster.radius if ability.melee else reach
        cast_reach = reach
        blind = caster.is_blind()
        if blind:
            reach = min(reach, 1 + caster.radius)
        bound = (caster.x, caster.y, math.ceil(reach))
        if not ability.can_target_empty or ability.must_target_empty:
            return bound, None
        return bound, (*bound, cast_reach, caster.radius, ability.melee, blind, ability.must_target_walkable,
                       ability.can_target_self, requires_los, ability.cast_on_walls)

    def _line_of_sight(self, level, x, y, light_walls, candidates=None):
        key = (x, y, light_walls)
        cached = self.sight.get(key)
        if cached is not None:
            return cached if candidates is None else cached & candidates
        valid = np.ones((LEVEL_SIZE, LEVEL_SIZE), dtype=bool) if candidates is None else candidates.copy()
        if not light_walls:
            transparent = terrain_grids(level)[1]
            if not transparent[y, x]:
                valid.fill(False)
            else:
                valid &= transparent
        if valid.any():
            forward = level.get_fov_map(x, y, light_walls)
            # can_see accepts either direction, with opaque endpoints rejected
            # before either map lookup when light_walls is disabled.
            for row, col in zip(*np.nonzero(valid & ~forward)):
                reverse = level.get_fov_map(int(col), int(row), light_walls)
                valid[row, col] = reverse[y, x]
        if candidates is None:
            self.sight[key] = valid
        return valid

    def _direct_coverage(self, ability, method, signature):
        x, y, _, reach, *rules = signature
        dx, dy = abs(_X - x), abs(_Y - y)
        level = ability.caster.level
        if method is self.ranged:
            requires_los, light_walls = rules
            valid = dx * dx + dy * dy <= reach * reach
        elif method is self.leap:
            requires_los, = rules
            light_walls = False
            valid = _DISTANCE[dy, dx] <= reach
        else:
            radius, melee, blind, walkable, self_target, requires_los, light_walls = rules
            near = (dx <= 1 + radius) & (dy <= 1 + radius)
            if melee:
                valid = near.copy()
            else:
                valid = (dx <= reach) & (dy <= reach) & (dx * dx + dy * dy <= reach * reach)
                if blind:
                    valid &= near
            if not self_target:
                valid[y, x] = False
            if walkable:
                valid &= terrain_grids(level)[0]
        valid &= self.targetable
        if requires_los:
            valid = self._line_of_sight(level, x, y, light_walls, valid)
        return np.flatnonzero(valid)

    def _burst_coverage(self, ability, Level):
        # SimpleBurst.can_threaten tests membership in this same engine impact
        # footprint and clips it by the raw radius. Generate the burst once.
        caster = ability.caster
        points = ability.get_impacted_tiles(caster.x, caster.y)
        cells = {p.y * LEVEL_SIZE + p.x for p in points
                 if p in self.tiles and Level.distance(caster, p) <= ability.radius}
        return np.fromiter(cells, dtype=np.intp)

    def _breath_coverage(self, ability):
        # The engine predicate only tests membership in this footprint. Calling
        # the engine once also populates its cone cache for monster targeting.
        points = self.breath_coverage(ability)
        return np.fromiter((y * LEVEL_SIZE + x for x, y in self.tiles.intersection(points)), dtype=np.intp)

    def _coverage(self, predicate, bounds):
        if bounds == ():
            return np.empty(0, dtype=np.intp)
        if bounds is None:
            candidates = self.tiles
        else:
            x0, y0, reach = bounds
            candidates = ((x, y)
                          for y in range(max(0, y0 - reach), min(LEVEL_SIZE, y0 + reach + 1))
                          for x in range(max(0, x0 - reach), min(LEVEL_SIZE, x0 + reach + 1))
                          if (x, y) in self.tiles)
        return np.fromiter((y * LEVEL_SIZE + x for x, y in candidates if predicate(x, y)), dtype=np.intp)
