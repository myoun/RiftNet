"""Gymnasium environment for Rift Wizard 3 runs."""

from collections import Counter
import gc
from dataclasses import replace
from pathlib import Path
from functools import lru_cache
import math
import random
import zlib

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import tcod.path

from .adapter import (EQUIPMENT_COUNT, EQUIPMENT_OFFSET, FIXED_BUILD, LEVEL_SIZE, MAX_SPELLS,
                      AUTOMATIC_SHRINES, CRAFT_ACTIONS, CRAFT_CANCEL, CRAFT_METRICS, CRAFT_OFFSET, SHRINE_ACTIONS, Action, SHOP_ACTIONS, SHOP_DONE, SHOP_OFFSET, SPELL_CATALOG_SIZE, SUMMONER_BUILD,
                      UPGRADE_OFFSET, UPGRADES_PER_SPELL, HeadlessSession, IllegalAction,
                      REROLL_RIFTS, action_count, action_slot, bind_rift, can_reroll_rifts, close_shop, decode, indexed_catalog, legal_actions, open_rifts, preview_open_rifts, shop_items,
                      preserve_shop_slots, random_starting_spell, shrine_slots, shop_item, spell_at, starting_spell_pool, terrain_grids)
from .install import discover
from .desc_tags import DescIndex, MAX_EQUIPMENT
from .full_info import TILE_FIELDS, UPGRADE_SLOTS, craft_space, full_info_space, observe_craft, observe_full_info, observe_shrines, shrine_space
from .tactical import TacticalOverlay


LAST_REALM = 21
SHOP_TAGS = ("Arcane", "Blood", "Chaos", "Conjuration", "Dark", "Dragon", "Enchantment", "Eye",
             "Fire", "Holy", "Ice", "Lightning", "Metallic", "Nature", "Orb", "Ritual", "Slime",
             "Sorcery", "Translocation", "Word")
SHOP_FEATURES = ("owned", "available", "cost", "range", "damage", "recipe_size",
                 "trinket", "headwear", "armor", "footwear", "weapon",
                 *SHOP_TAGS, "prior")
SHOP_COUNTS = ("spells_bought", "upgrades_bought", "equipment_crafted")
def craft_rates(counts):
    if "component_picks" not in counts:
        return {}
    crafts = counts["equipment_crafted"]
    picks = counts["component_picks"]
    return {
        "component_picks_per_craft": round(picks / crafts, 4) if crafts else None,
        "craft_off_rule_fraction": round(counts["crafts_off_rule"] / crafts, 4) if crafts else None,
        "component_effect_fraction": round(counts["component_effects"] / picks, 4) if picks else None,
    }


MAX_SHOP_ACTIONS = 16
BOARD_CHANNELS = ("walkable", "transparent", "player", "ally", "enemy", "unit_hp",
                  "rift_locked", "rift_open", "sp_orb", "pickup")
PLAYER_FEATURES = ("hp_fraction", "deploying", "realm_fraction", "level_cleared", "max_hp", "sp")
SPELL_FEATURES = ("owned", "ready", "charges_fraction", "range", "radius", "damage", "self_target",
                  "target_empty")
MONSTER_ID_BUCKETS = 2048
DAMAGE_TAGS = ("Fire", "Ice", "Lightning", "Dark", "Holy", "Arcane", "Poison", "Physical")
UNIT_FEATURES = ("max_hp", "cur_hp", "shields", "is_lair", "is_boss", "stationary", "flying",
                 *(f"resist_{tag.lower()}" for tag in DAMAGE_TAGS), "damage", "range")
PORTAL_FEATURES = ("boss_count", "component_count", "previewed", "enemy_max_hp", "enemy_count", "spawner_count")
_CHANNEL = {name: index for index, name in enumerate(BOARD_CHANNELS)}
# Walking distance (8-way, through walkable tiles) from every tile to the nearest goal of each kind,
# divided by FAR_DISTANCE; 1 means unreachable or no such goal. Derived from the board alone.
DISTANCE_CHANNELS = ("to_enemy", "to_rift", "to_pickup")
FAR_DISTANCE = 2 * LEVEL_SIZE
# Potential-based shaping: phi = PLAYER_POTENTIAL * player HP fraction
#                                - ENEMY_POTENTIAL * sum of hostile HP fractions / hostiles at realm start
#                                - PICKUP_POTENTIAL * Memory Orbs and Ruby Hearts left on the floor.
# Damage, kills and pickups raise phi; new spawns and damage taken lower it, so farming spawns earns nothing.
# Scaling the enemy term by the realm's starting enemy count makes clearing any realm worth the same
# +ENEMY_POTENTIAL. Unscaled, a fresh realm's dozens of enemies dropped phi by ~2-3 on arrival, so
# entering a portal scored about -2 and dying among many enemies about +2 (balanced only in expectation).
PLAYER_POTENTIAL = 0.5
ENEMY_POTENTIAL = 1.0
PICKUP_POTENTIAL = 0.1


def observation_space(*, distance_maps: bool, monster_info: bool, portal_info: bool,
                      rift_choice: bool = False, build_choice: bool = False, observe_prior_weight: bool = False,
                      full_info: bool = False, shrines: bool = False, craft_choice: bool = False,
                      rift_reroll: bool = False, desc_tags: bool = False) -> spaces.Dict:
    observation = {
        "board": spaces.Box(0, 1, (len(BOARD_CHANNELS), LEVEL_SIZE, LEVEL_SIZE), np.float32),
        "player": spaces.Box(0, 1, (len(PLAYER_FEATURES),), np.float32),
        "spells": spaces.Box(0, 1, (MAX_SPELLS, len(SPELL_FEATURES)), np.float32),
        "spell_ids": spaces.Box(0, SPELL_CATALOG_SIZE - 1, (MAX_SPELLS,), np.int64),
    }
    if distance_maps:
        observation["distance"] = spaces.Box(0, 1, (len(DISTANCE_CHANNELS), LEVEL_SIZE, LEVEL_SIZE), np.float32)
    if monster_info:
        observation["unit_ids"] = spaces.Box(0, MONSTER_ID_BUCKETS - 1, (LEVEL_SIZE, LEVEL_SIZE), np.int64)
        observation["units"] = spaces.Box(-1, 1, (len(UNIT_FEATURES), LEVEL_SIZE, LEVEL_SIZE), np.float32)
    if portal_info:
        observation["portal_ids"] = spaces.Box(0, MONSTER_ID_BUCKETS - 1, (2, LEVEL_SIZE, LEVEL_SIZE), np.int64)
        observation["portals"] = spaces.Box(0, 1, (len(PORTAL_FEATURES), LEVEL_SIZE, LEVEL_SIZE), np.float32)
    if rift_choice:
        observation["rift_choice"] = spaces.Box(0, 1, (3,), np.float32)
    if rift_reroll:
        observation["rift_rerolls"] = spaces.Box(0, np.inf, (1,), np.float32)
    if build_choice:
        observation["shop_items"] = spaces.Box(0, 1, (SHOP_DONE - SHOP_OFFSET + 1, len(SHOP_FEATURES)), np.float32)
        observation["shop_state"] = spaces.Box(0, 1, (2 + len(SHOP_TAGS) + int(observe_prior_weight),), np.float32)
    if craft_choice:
        observation.update(craft_space())
    if shrines:
        observation.update(shrine_space())
    if full_info:
        observation.update(full_info_space())
        if rift_choice and portal_info:
            preview_fields = {key: observation[key] for key in ("board", *TILE_FIELDS, "distance", "units", "unit_ids", "shrine_tiles")
                              if key in observation}
            preview_fields["tile"] = spaces.Discrete(LEVEL_SIZE ** 2)
            observation["rift_previews"] = spaces.Sequence(spaces.Dict(preview_fields))
    if desc_tags:
        observation["spell_upgrade_desc"] = spaces.Box(0, 32767, (MAX_SPELLS, UPGRADE_SLOTS), np.int16)
        observation["equipment_desc_ids"] = spaces.Box(0, 32767, (MAX_EQUIPMENT,), np.int16)
        observation["spell_id_hidden"] = spaces.Box(0, 1, (MAX_SPELLS,), np.bool_)
        if build_choice:
            observation["upgrade_desc_ids"] = spaces.Box(0, 32767, (MAX_SPELLS * UPGRADES_PER_SPELL,), np.int16)
            observation["shop_id_hidden"] = spaces.Box(0, 1, (SHOP_DONE - SHOP_OFFSET + 1,), np.bool_)
    return spaces.Dict(observation)


def validate_forced_options(build_choice, forced_prob, forced_max):
    if not 0 <= forced_prob <= 1:
        raise ValueError("forced_prob must be between 0 and 1")
    if not isinstance(forced_max, int) or forced_max < 1:
        raise ValueError("forced_max must be a positive integer")
    if not build_choice and (forced_prob or forced_max != 3):
        raise ValueError("forced purchases require build_choice")


class RiftEnv(gym.Env):
    """Play a Rift Wizard 3 run.

    The episode ends on death, on victory in the last realm, or on arrival in ``until_realm``
    (``None`` plays the whole run). ``max_steps`` limits the decisions spent in one realm. The base
    reward is +1 for each new realm, +1 for victory and -1 for death. With ``shaping=True`` the
    potential-based term ``gamma * phi(s') - phi(s)`` is added, with ``phi = 0`` at termination;
    ``info["base_reward"]`` always holds the unshaped reward. With ``auto_spend=True`` shrine menus
    opened by stepping on them are closed and SP buys the fixed build (``adapter.spend_sp``).
    """

    def __init__(self, game_dir: str | Path | None = None, max_steps: int = 120, *,
                 shaping: bool = False, gamma: float = 0.99, until_realm: int | None = 2,
                 auto_spend: bool = False, distance_maps: bool = False,
                 monster_info: bool = False, portal_info: bool = False, auto_preview: bool = False,
                 rift_choice: bool = False, build_choice: bool = False, full_info: bool = False,
                 rift_reroll: bool = False,
                 build: tuple[str, ...] = FIXED_BUILD, prior_rule: str = "list",
                 prior_mix: float = 0.0, prior_weight: float | None = None,
                 observe_prior_weight: bool = False, start_spell: str | None = None,
                 start_pool: list[str] | None = None, forced_prob: float = 0.0, forced_max: int = 3,
                 pin_unit_hashes: bool = False,
                 shop_anytime: bool = False, shrines: bool = False, bonus_practice: float = 0.0,
                 evaluation_metrics: bool = False, craft_choice: bool = False,
                 curriculum: float = 0.0, curriculum_span: int = 2, spell_bans: bool = False,
                 ban_episode_frac: float = 0.5, exam_practice: str | Path | None = None,
                 exam_practice_frac: float = 0.5, pickup_reward: float = 0.0,
                 desc_tags: bool = False, id_dropout: float = 0.0,
                 seed_mode: bool = False):
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        if until_realm is not None and not 2 <= until_realm <= LAST_REALM:
            raise ValueError(f"until_realm must be between 2 and {LAST_REALM}, or None")
        self.max_steps = max_steps
        self.shaping = shaping
        self.gamma = gamma
        self.until_realm = until_realm
        if not 0 <= bonus_practice <= 1:
            raise ValueError("bonus_practice must be between 0 and 1")
        # Step 14 options. Every one is off by default and then changes nothing: no extra RNG draws,
        # observations, masks or rewards.
        if not 0 <= curriculum <= 1:
            raise ValueError("curriculum must be between 0 and 1")
        if curriculum and until_realm is not None:
            raise ValueError("curriculum requires full runs (until_realm=None)")
        self._curriculum = None
        if curriculum:
            from .curriculum import CurriculumPractice

            self._curriculum = CurriculumPractice(curriculum, curriculum_span)
        if not 0 <= ban_episode_frac <= 1:
            raise ValueError("ban_episode_frac must be between 0 and 1")
        if spell_bans and not (build_choice or shop_anytime or craft_choice):
            raise ValueError("spell_bans require build_choice, shop_anytime or craft_choice")
        self.spell_bans = spell_bans
        self.ban_episode_frac = ban_episode_frac
        self.ban_probs = None  # per spell-catalog index ban probability (a live shared array in training)
        self._banned = frozenset()  # shop slots of the spells banned this episode
        self._banned_names = ()
        self._spell_purchases = []
        self._exam_practice = None
        self._exam_usage = None
        if exam_practice is not None:
            if not curriculum:
                raise ValueError("exam_practice needs curriculum episodes to grant items in")
            from .exam_practice import ExamPractice

            self._exam_practice = ExamPractice.load(exam_practice, exam_practice_frac)
        if pickup_reward < 0 or not math.isfinite(pickup_reward):
            raise ValueError("pickup_reward must be a non-negative number")
        self.pickup_reward = pickup_reward
        self._pickups = None
        if not 0 <= id_dropout <= 1:
            raise ValueError("id_dropout must be between 0 and 1")
        if id_dropout and not desc_tags:
            raise ValueError("id_dropout requires desc_tags")
        self.desc_tags = desc_tags
        self.id_dropout = id_dropout
        self.seed_mode = bool(seed_mode)
        self.id_dropout_p = None  # optional live 1-element shared float64 array during training
        self._desc_index = None
        self._hidden_spells = frozenset()
        self._hidden_upgrades = frozenset()
        self._hidden_equipment = frozenset()
        self._shop_upgrade_desc = None
        self._shop_id_hidden = None
        self.shop_anytime = shop_anytime
        self.shrines = shrines
        self.craft_choice = craft_choice
        self.bonus_practice = bonus_practice
        self.evaluation_metrics = evaluation_metrics
        self._evaluation_purchase = None
        self.auto_spend = auto_spend and not shop_anytime
        self.distance_maps = distance_maps
        self.monster_info = monster_info
        self.portal_info = portal_info
        self.full_info = full_info
        self._tactical = None
        self._observation_revision = 0
        # A player may enter each open rift and cancel to read its realm. With this flag the env
        # does that for every rift as soon as they open, so the choice is just walking to one.
        self.auto_preview = portal_info and auto_preview
        if rift_choice and not self.auto_preview:
            raise ValueError("rift_choice requires portal_info and auto_preview")
        if rift_reroll and not rift_choice:
            raise ValueError("rift_reroll requires rift_choice")
        self.rift_choice = rift_choice
        self.rift_reroll = rift_reroll
        build_choice = self.build_choice = build_choice or shop_anytime or craft_choice
        validate_forced_options(build_choice, forced_prob, forced_max)
        self.start_spell = start_spell
        self.start_pool = tuple(dict.fromkeys(start_pool)) if start_pool is not None else None
        # Optional sampling weights aligned with start_pool (a live shared array during training).
        self.start_weights = None
        self.forced_prob = forced_prob
        self.forced_max = forced_max
        self._before_forced_buy = None
        self._spawn_ids = {}
        self._previewed = set()
        self.build = tuple(build)
        if prior_rule not in ("list", "greedy"):
            raise ValueError("prior_rule must be list or greedy")
        self.prior_rule = prior_rule
        if not 0 <= prior_mix <= 1:
            raise ValueError("prior_mix must be between 0 and 1")
        if prior_weight is not None and not 0 <= prior_weight <= 1:
            raise ValueError("prior_weight must be between 0 and 1")
        self.prior_mix = prior_mix
        self.fixed_prior_weight = prior_weight
        self.observe_prior_weight = observe_prior_weight or prior_mix > 0
        self.action_space = spaces.Discrete(action_count(portal_info=portal_info, rift_choice=rift_choice,
                                                         build_choice=build_choice, shop_anytime=shop_anytime, shrines=shrines,
                                                         craft_choice=craft_choice, rift_reroll=rift_reroll))
        self.observation_space = observation_space(distance_maps=distance_maps, monster_info=monster_info,
                                                   portal_info=portal_info, rift_choice=rift_choice,
                                                   build_choice=build_choice,
                                                   observe_prior_weight=self.observe_prior_weight, full_info=full_info, shrines=shrines,
                                                   craft_choice=craft_choice, rift_reroll=rift_reroll,
                                                   desc_tags=desc_tags)
        self.session = HeadlessSession(discover(game_dir), pin_unit_hashes=pin_unit_hashes)
        gc.set_threshold(7000, 10, 10)
        self._catalog = None
        self._mask = np.zeros(self.action_space.n, dtype=bool)
        self._done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self._exam_usage is not None:
            self._exam_usage.finish()
            self._exam_usage = None
        curriculum = self._curriculum
        if curriculum is not None:
            curriculum.restore_seconds = None
            if curriculum.available() and self.np_random.random() < curriculum.probability:
                realm, payload = curriculum.choose(self.np_random)
                curriculum.restore(self, realm, payload)
                self._sample_prior_weight()
                self._begin_episode(restored=True)
                return self._observation(), self._info()
            curriculum.begin()
        self._done = True
        self._steps = self._realm_steps = 0
        engine_seed = int(seed) if seed is not None else int(self.np_random.integers(2**32))
        self.forced_buys = []
        self.bonus_buys = []
        self._practice_episode = self._practice_pending = False
        self._shrine_visits = self._shrine_purchases = 0
        self._craft_metrics = dict.fromkeys(CRAFT_METRICS, 0) if self.craft_choice else None
        if self.evaluation_metrics:
            self._counts = dict.fromkeys(SHOP_COUNTS, 0)
            self.auto_buys = set()
        self._forced_remaining = 0
        start_spell = self.start_spell
        if start_spell == "random":
            start_spell = self._random_start
        seed_mode = options.get("seed_mode") if options else None
        if seed_mode is None and self.seed_mode:
            seed_mode = str(engine_seed)
        if seed_mode is not None:
            self.session.reset(engine_seed, start_spell=start_spell, seed_mode=seed_mode)
        elif start_spell is None:
            self.session.reset(engine_seed)
        else:
            self.session.reset(engine_seed, start_spell=start_spell)
        if self._evaluation_purchase is not None:
            self._evaluation_purchase.game = self.session.game
        if self.shrines:
            preserve_shop_slots(self.session.game)
        if self.desc_tags and self._desc_index is None:
            self._desc_index = DescIndex.from_game(self.session.game)
        if self.forced_prob and self.np_random.random() < self.forced_prob:
            self._forced_remaining = int(self.np_random.integers(1, self.forced_max + 1))
        self._sample_prior_weight()
        if self._catalog is None:
            names = [spell.name for spell in self.session.game.all_player_spells]
            if len(names) >= SPELL_CATALOG_SIZE:
                raise ValueError(f"The spell catalog has {len(names)} spells; raise SPELL_CATALOG_SIZE.")
            self._catalog = {name: index + 1 for index, name in enumerate(names)}
        self._done = False
        if self.bonus_practice:
            self._practice_episode = bool(self.np_random.random() < self.bonus_practice)
        if self.build_choice:
            self._shop_signature = None
            self._counts = dict.fromkeys(SHOP_COUNTS, 0)
            if self._forced_remaining or self._practice_episode:
                with self.session.scope():
                    self._open_shop()
            else:
                self._open_shop()
        elif self._practice_episode:
            with self.session.scope():
                self._buy_practice()
        if self.rift_choice:
            self._rift_choices = 0
            self._chosen_rift = None
            self._choosing_rift = False
        if self.rift_reroll:
            self._rift_rerolls = 0
            self._reroll_available_realms = set()
        self._start_realm()
        self._potential = self._phi()
        self._begin_episode(restored=False)
        self._update_mask()
        return self._observation(), self._info()

    def _draw_id_dropout(self):
        p = float(self.id_dropout_p[0]) if self.id_dropout_p is not None else self.id_dropout
        if p <= 0.0:
            self._hidden_spells = frozenset()
            self._hidden_upgrades = frozenset()
            self._hidden_equipment = frozenset()
            return
        idx = self._desc_index
        rng = self.np_random
        self._hidden_spells = frozenset(
            name for name, draw in zip(idx.spell_names, rng.random(len(idx.spell_names))) if draw < p
        )
        self._hidden_upgrades = frozenset(
            pair for pair, draw in zip(idx.upgrade_keys, rng.random(len(idx.upgrade_keys))) if draw < p
        )
        self._hidden_equipment = frozenset(
            name for name, draw in zip(idx.equipment_names, rng.random(len(idx.equipment_names))) if draw < p
        )
        self._shop_signature = None

    def _begin_episode(self, *, restored):
        """Per-episode setup of the step 14/15 options. Does nothing (and draws nothing) when all are off."""
        if self._curriculum is not None and not restored:
            self._curriculum.visits[self.session.game.level_num] = False
        self._spell_purchases = []
        if self.pickup_reward:
            self._pickups = Counter()
        if self.spell_bans:
            self._draw_bans()
        if self.desc_tags:
            if self._desc_index is None:
                self._desc_index = DescIndex.from_game(self.session.game)
            self._draw_id_dropout()
        granted = restored and self._exam_practice is not None and self._grant_exam_item()
        if restored and (self.spell_bans or granted or self._hidden_spells or self._hidden_upgrades or self._hidden_equipment):
            if granted:
                self._observation_revision += 1
            self._shop_signature = None
            self._update_mask()

    def _draw_bans(self):
        self._banned, self._banned_names = frozenset(), ()
        probabilities = self.ban_probs
        if probabilities is None or not self.np_random.random() < self.ban_episode_frac:
            return
        from .spell_bans import draw_bans

        indices = draw_bans(self.np_random, np.array(probabilities, dtype=np.float64))  # copy: trainer rewrites it
        self._banned = frozenset(SHOP_OFFSET + int(i) for i in indices)
        names = {index: spell.name for index, spell in indexed_catalog(self.session.game)}
        self._banned_names = tuple(names[int(i)] for i in indices if int(i) in names)
        self._shop_signature = None

    def _grant_exam_item(self):
        practice = self._exam_practice
        if not self.np_random.random() < practice.fraction:
            return False
        for index in practice.order(self.np_random):
            usage, reason = practice.grant(self, index)
            if usage is not None:
                self._exam_usage = usage
                return True
        return False

    @property
    def _pickup_types(self):
        Level = self.session.engine.Level
        return Level.MemoryOrb, Level.HeartDot, Level.ComponentPickup

    def _collected(self, floor_items, level, held_before):
        """Items of ``floor_items`` the player really picked up during the step just taken.

        An item counts when it left the level's props and its effect shows on the player: SP for a
        Memory Orb, max HP for a Ruby Heart, a held component for a component. Items that merely
        vanished (the final boss rewrites terrain) or could not be held would not count. The game has
        no component or SP cap, so every pickup normally counts; creating items never does.
        """
        if not floor_items:
            return 0
        player = self.session.game.p1
        remaining = {id(prop) for prop in level.props}
        gone = [prop for prop in floor_items if id(prop) not in remaining]
        if not gone:
            return 0
        xp, max_hp, components = held_before
        kinds = {"MemoryOrb": ("memory_orb", max(0, player.xp - xp)),
                 "HeartDot": ("ruby_heart", max(0, player.max_hp - max_hp) // 25),
                 "ComponentPickup": ("component", max(0, len(player.components) - components))}
        counted = Counter(type(prop).__name__ for prop in gone)
        total = 0
        for name, (kind, effect) in kinds.items():
            picked = min(counted.get(name, 0), effect)
            if picked:
                self._pickups[kind] += picked
                total += picked
        return total

    def _sample_prior_weight(self):
        self.prior_weight = self.fixed_prior_weight if self.fixed_prior_weight is not None else 1.0
        if (self.build_choice and self.fixed_prior_weight is None and self.prior_mix
                and self.np_random.random() < self.prior_mix):
            self.prior_weight = float(self.np_random.random())

    def step(self, action):
        if self._done:
            raise gym.error.ResetNeeded("Calling step requires an active episode. Call reset first.")
        if not self.action_space.contains(action) or not self._mask[int(action)]:
            raise IllegalAction(f"Action slot is masked or out of range: {action}")
        with self.session.scope():
            reward, terminated, truncated, info = self._step(decode(int(action)))
        if self.full_info:
            self._observation_revision += 1
        return self._observation(), reward, terminated, truncated, info

    def _step(self, chosen):
        game, engine = self.session.game, self.session.engine
        if chosen.kind in (*SHOP_ACTIONS, *SHRINE_ACTIONS, *CRAFT_ACTIONS, "choose_rift", "reroll_rifts"):
            return self._step_phase(chosen)
        was_cleared = game.level_cleared
        old_sp = game.p1.xp
        cast_on_enemy = False
        if chosen.kind == "cast":
            target = game.cur_level.tiles[chosen.x][chosen.y].unit
            cast_on_enemy = target is not None and engine.Level.are_hostile(game.p1, target)
        realm, won = game.level_num, game.victory
        was_deploying = game.deploying
        pickup_level = game.next_level if chosen.kind == "deploy" else game.cur_level
        previous_position = None if chosen.kind == "deploy" else (game.p1.x, game.p1.y)
        automatic = ()
        if self.shrines or self.evaluation_metrics:
            automatic = tuple(prop for prop in pickup_level.props if type(prop).__name__ in AUTOMATIC_SHRINES)
        floor_items = ()
        if self.pickup_reward:
            floor_items = [prop for prop in pickup_level.props if isinstance(prop, self._pickup_types)]
            held_before = (game.p1.xp, game.p1.max_hp, len(game.p1.components))
        if self._exam_usage is not None:
            self._exam_usage.before(chosen, self._mask)
        self.session._step(chosen)
        if self.shrines or self.evaluation_metrics:
            consumed = sum(prop not in pickup_level.props for prop in automatic)
            position = (game.p1.x, game.p1.y)
            unsuccessful = (position != previous_position and any(
                prop in pickup_level.props and (prop.x, prop.y) == position for prop in automatic))
            self._shrine_visits += int(bool(game.cur_level.cur_shop)) + consumed + unsuccessful
            self._shrine_purchases += consumed
        entered_preview = game.deploying and not was_deploying
        if self.portal_info and entered_preview:
            self._previewed.add(game.cur_level.cur_portal)
        if self.auto_preview and game.level_cleared and not (game.deploying or game.gameover or game.victory):
            preview_open_rifts(game, engine.Level, self._previewed)
        if not (game.gameover or game.victory):
            if not self.shrines and (self.shop_anytime or self.auto_spend):
                close_shop(game)
            if self.auto_spend and not self.build_choice and not game.cur_level.cur_shop:
                observe = self._evaluation_purchase
                purchases = self.session._manage(self.build, observe=observe.fixed if observe else None)
                if self.evaluation_metrics:
                    spell_names = {spell.name for spell in game.p1.spells}
                    spells = spell_names.intersection(purchases)
                    self.auto_buys.update(spells)
                    self._counts["spells_bought"] += len(spells)
                    self._counts["upgrades_bought"] += len(purchases) - len(spells)
        if not (game.gameover or game.victory or game.deploying):
            if game.level_num != realm or (game.level_cleared and not was_cleared and not self.shop_anytime):
                if self.build_choice:
                    self._open_shop()
                elif self._practice_episode:
                    self._buy_practice()
            elif self.shop_anytime and self._forced_remaining and game.p1.xp > old_sp:
                self._buy_forced()
        if self.rift_choice:
            if game.level_num != realm:
                self._chosen_rift = None
                self._choosing_rift = False
            elif game.level_cleared and not was_cleared and not game.deploying:
                self._choosing_rift = len(open_rifts(game, engine)) >= 2
        self._steps += 1
        self._realm_steps = 1 if game.level_num != realm else self._realm_steps + 1
        terminated = bool(game.gameover or game.victory or
                          (self.until_realm is not None and game.level_num >= self.until_realm))
        truncated = not terminated and self._realm_steps >= self.max_steps
        curriculum = self._curriculum
        capture_entry = curriculum is not None and curriculum.on_step(game, game.level_num != realm)
        if curriculum is not None and not terminated and curriculum.reaches_span(game):
            # The practiced realms are behind us: end the episode as a truncation so the value is bootstrapped.
            truncated = True
        self._done = terminated or truncated
        if curriculum is not None and self._done:
            curriculum.finish(game)
        if self._done:
            if self.build_choice:
                self._shopping = False
            if self.rift_choice:
                self._choosing_rift = False
        base = -1.0 if game.gameover else float(game.level_num - realm + (game.victory and not won))
        reward = base
        if game.level_num != realm and not terminated:
            self._start_realm()
        potential = 0.0 if terminated else self._phi()
        preview_action = self.portal_info and (entered_preview or chosen.kind == "abort_deploy")
        # Previewing and cancelling both stay in the current realm. Skip the discount-only
        # reward on these decisions, while still charging the normal step budget.
        if self.shaping and not preview_action:
            reward += self.gamma * potential - self._potential
        if self.pickup_reward:
            # Paid for every item that left the floor into the player's hands, in or out of combat. The
            # base reward and the unshaped long-horizon reward stay untouched.
            collected = self._collected(floor_items, pickup_level, held_before)
            reward += self.pickup_reward * collected
        self._potential = potential
        self._mask.fill(False)
        if not self._done:
            self._set_legal_mask()
        if curriculum is not None:
            # Episodes with a granted item hold engine hooks that must not travel into a snapshot.
            if (capture_entry and not self._done and self._exam_usage is None
                    and curriculum.wants_capture(game.level_num, self.np_random)):
                curriculum.capture(self)
        info = self._info()
        info.update(base_reward=base, cast=chosen.kind == "cast", cast_on_enemy=cast_on_enemy)
        return reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        return self._mask.copy()

    def close(self):
        self._done = True
        self._mask.fill(False)
        if self._curriculum is not None:
            self._curriculum.snapshots.clear()
        if self._exam_usage is not None:
            self._exam_usage.finish()
            self._exam_usage = None
        self.session.close()

    def _update_mask(self):
        self._mask.fill(False)
        if not self._done:
            with self.session.scope():
                self._set_legal_mask()

    def _set_legal_mask(self):
        game, engine = self.session.game, self.session.engine
        selection = getattr(game, "_riftnet_craft", None) if self.craft_choice else None
        if selection is not None:
            self._mask[CRAFT_CANCEL] = True
            self._mask[[CRAFT_OFFSET + i for i in selection.legal_slots()]] = True
            return
        local_shrine_slots = shrine_slots(game, engine) if self.shrines else ()
        if self.shrines and game.cur_level.cur_shop:
            self._mask[list(local_shrine_slots)] = True
            return
        if self.build_choice and self._shopping and not self.shop_anytime:
            self._refresh_shop()
            if self._shop_slots and not game.cur_level.cur_shop:
                self._mask[list(legal_actions(game, engine, shopping=True, shop_slots=self._shop_slots))] = True
                return
            self._shopping = False
        if self.rift_choice:
            slots = legal_actions(game, engine, allow_abort=self.portal_info,
                                  choosing_rift=self._choosing_rift, chosen_rift=self._chosen_rift)
        else:
            slots = legal_actions(game, engine, allow_abort=self.portal_info)
        self._mask[list((*slots, *local_shrine_slots))] = True
        if self.rift_reroll and can_reroll_rifts(game):
            self._mask[REROLL_RIFTS] = True
        if self.shop_anytime and not game.cur_level.cur_shop:
            self._refresh_shop()
            self._mask[self._shop_slots] = True

    def _random_start(self, game):
        weights = self.start_weights
        if weights is not None and self.start_pool is not None:
            weights = np.array(weights, dtype=np.float64)  # snapshot: the trainer may rewrite it
            total = weights.sum()
            if np.isfinite(total) and total > 0 and (weights >= 0).all():
                pool = self.start_pool
                if any(name not in starting_spell_pool(game) for name in pool):
                    raise ValueError("start_pool must contain affordable starting spells")
                return pool[int(self.np_random.choice(len(pool), p=weights / total))]
        return random_starting_spell(game, self.np_random, self.start_pool)

    def _open_shop(self):
        self._shopping = not self.shop_anytime
        self._shop_actions = 0
        self._buy_forced()
        if self._practice_episode:
            self._buy_practice()

    def _buy_forced(self):
        game = self.session.game
        while self._forced_remaining and not game.cur_level.cur_shop:
            available = [(slot, spell.name) for slot, spell in shop_items(game)
                         if slot < UPGRADE_OFFSET and not game.has_upgrade(spell) and game.can_shop(spell)]
            if not available:
                break
            slot, name = available[int(self.np_random.integers(len(available)))]
            action = decode(slot)
            if self._before_forced_buy is not None:
                self._before_forced_buy(action)
            observe = self._evaluation_purchase
            finish = observe.automatic("forced", action) if observe else None
            self.session._step(action, shop_anytime=self.shop_anytime)
            if finish:
                finish()
            self.forced_buys.append(name)
            self._forced_remaining -= 1

    def _buy_practice(self):
        game = self.session.game
        self._practice_pending = bool(game.cur_level.cur_shop)
        if self._practice_pending:
            return
        candidates = {"buy_spell": [], "buy_upgrade": []}
        # Use the regular spell/upgrade gates with a budget large enough for any catalog level.
        xp = game.p1.xp
        try:
            game.p1.xp = max(xp, max((game.get_upgrade_cost(s) for s in game.all_player_spells), default=0))
            for slot, item in shop_items(game):
                if slot >= EQUIPMENT_OFFSET:
                    break
                if slot < UPGRADE_OFFSET and game.can_shop(item):
                    candidates["buy_spell"].append(slot)
        finally:
            game.p1.xp = xp
        if candidates["buy_spell"]:
            self._practice_buy(decode(int(self.np_random.choice(candidates["buy_spell"]))))
        try:
            game.p1.xp = max(xp, max((game.get_upgrade_cost(u)
                                     for spell in game.p1.spells for u in spell.spell_upgrades), default=0))
            for slot, item in shop_items(game):
                if UPGRADE_OFFSET <= slot < EQUIPMENT_OFFSET and game.can_shop(item):
                    candidates["buy_upgrade"].append(slot)
        finally:
            game.p1.xp = xp
        if candidates["buy_upgrade"]:
            self._practice_buy(decode(int(self.np_random.choice(candidates["buy_upgrade"]))))

    def _practice_buy(self, action):
        game = self.session.game
        item = shop_item(game, action)
        bonus = replace(action, kind=action.kind.replace("buy_", "bonus_"))
        if self._before_forced_buy is not None:
            self._before_forced_buy(bonus)
        observe = self._evaluation_purchase
        finish = observe.automatic("bonus", action) if observe else None
        self.session._step(bonus, shop_anytime=self.shop_anytime)
        if finish:
            finish()
        self.bonus_buys.append({"kind": action.kind, "name": item.name,
                                "level": getattr(item, "level", 0), "realm": game.level_num})

    def _step_phase(self, chosen):
        off_prior = None
        if chosen.kind in SHOP_ACTIONS:
            off_prior = action_slot(chosen) != self._shop_prior_slot
        game = self.session.game
        shop = game.cur_level.cur_shop
        purchase = (chosen.kind == "shrine_pick" and
                    getattr(shop, "stage", 0) >= getattr(shop, "stages", 0))
        bought_spell = None
        if self.spell_bans and chosen.kind == "buy_spell":
            bought_spell = shop_item(game, chosen).name
        self.session._step(chosen, shop_anytime=self.shop_anytime, craft_choice=self.craft_choice,
                           craft_metrics=self._craft_metrics)
        selecting = self.craft_choice and getattr(game, "_riftnet_craft", None) is not None
        if selecting:
            self._mask.fill(False)
            self._set_legal_mask()
            info = self._info()
            info.update(base_reward=0.0, cast=False, cast_on_enemy=False)
            if off_prior is not None:
                info["shop_off_prior"] = off_prior
            return 0.0, False, False, info
        if chosen.kind == "reroll_rifts":
            self._rift_rerolls += 1
            self._chosen_rift = None
            self._choosing_rift = len(open_rifts(game, self.session.engine)) >= 2
            self._previewed.clear()
            preview_open_rifts(game, self.session.engine.Level, self._previewed)
        elif chosen.kind in SHRINE_ACTIONS:
            self._shrine_visits += chosen.kind == "shrine_open"
            self._shrine_purchases += purchase
            if self.build_choice:
                self._shop_signature = None
            if not game.cur_level.cur_shop:
                if self._forced_remaining and (self.shop_anytime or self._shopping):
                    self._buy_forced()
                if self._practice_pending:
                    self._buy_practice()
        elif chosen.kind == "choose_rift":
            self._chosen_rift = (chosen.x, chosen.y)
            bind_rift(self.session.game, self.session.engine, self._chosen_rift)
            self._choosing_rift = False
            self._rift_choices += 1
        else:
            self._shop_actions += 1
            self._shopping = (not self.shop_anytime and chosen.kind != "shop_done"
                              and self._shop_actions < MAX_SHOP_ACTIONS)
            if chosen.kind not in ("shop_done", "craft_cancel"):
                purchase_kind = "craft" if chosen.kind == "component_pick" else chosen.kind
                self._counts[SHOP_COUNTS[SHOP_ACTIONS.index(purchase_kind)]] += 1
                self._shop_signature = None
                if bought_spell is not None:
                    self._spell_purchases.append(bought_spell)
        if chosen.kind != "reroll_rifts" and (self.shop_anytime or chosen.kind in SHRINE_ACTIONS):
            self._steps += 1
            self._realm_steps += 1
            self._done = self._realm_steps >= self.max_steps
        self._potential = self._phi()
        self._mask.fill(False)
        if not self._done:
            self._set_legal_mask()
        info = self._info()
        info.update(base_reward=0.0, cast=False, cast_on_enemy=False)
        if off_prior is not None:
            info["shop_off_prior"] = off_prior
        return 0.0, False, self._done, info

    def _refresh_shop(self):
        game, player = self.session.game, self.session.game.p1
        counts = tuple(player.component_tags.items())
        upgrades = tuple(buff for buff in player.buffs if getattr(buff, "prereq", None) is not None)
        signature = (player.xp, tuple(player.spells), upgrades, tuple(player.equipment), counts,
                     game.cur_level.cur_shop)
        catalogs = None
        if self.shrines:
            catalogs = (game.all_player_spells, game.all_player_items)
        if self._shop_signature == (signature, catalogs):
            return
        features = np.zeros(self.observation_space["shop_items"].shape, dtype=np.float32)
        if self.desc_tags:
            upgrade_desc = np.zeros(MAX_SPELLS * UPGRADES_PER_SPELL, dtype=np.int16)
            shop_hidden = np.zeros(SHOP_DONE - SHOP_OFFSET + 1, dtype=np.bool_)
        slots = []
        equipment = {item.name for item in player.equipment}
        next_spell = None
        cheapest = None
        largest_recipe = None
        # The untrained shop head follows the env's build list (FIXED_BUILD unless given).
        wanted = next((name for name in self.build if all(s.name != name for s in player.spells)), None)
        for slot, item in shop_items(game):
            row = features[slot - SHOP_OFFSET]
            if self.desc_tags:
                if slot < UPGRADE_OFFSET:
                    shop_hidden[slot - SHOP_OFFSET] = item.name in self._hidden_spells
                elif slot < EQUIPMENT_OFFSET:
                    spell_idx = (slot - UPGRADE_OFFSET) // UPGRADES_PER_SPELL
                    upgrade_desc[slot - UPGRADE_OFFSET] = self._desc_index.upgrade_row(
                        player.spells[spell_idx].name, item.name
                    )
                else:
                    shop_hidden[slot - SHOP_OFFSET] = item.name in self._hidden_equipment
            available = not game.cur_level.cur_shop and game.can_shop(item)
            if available and slot in self._banned:
                # A banned spell looks and acts like one the player cannot afford.
                available = False
            row[1] = available
            if available:
                slots.append(slot)
            if slot >= EQUIPMENT_OFFSET:
                row[0] = item.name in equipment
                recipe_amount = sum(amount for _, amount in item.recipe)
                row[5] = min(1, recipe_amount / 10)
                if self.prior_rule == "greedy" and available:
                    if largest_recipe is None or recipe_amount > largest_recipe[0]:
                        largest_recipe = (recipe_amount, slot)
                row[6 + item.slot] = 1
                continue
            cost = game.get_upgrade_cost(item)
            row[:3] = (game.has_upgrade(item), available, min(1, cost / 10))
            if slot < UPGRADE_OFFSET:
                row[3] = _fraction(_spell_stat(item, "range"), LEVEL_SIZE)
                row[4] = _log_fraction(_spell_stat(item, "damage"), 200)
                names = {tag.name for tag in item.tags}
                row[11:-1] = [tag in names for tag in SHOP_TAGS]
                if item.name == wanted and available:
                    next_spell = slot
            elif available and (cheapest is None or cost < cheapest[0]):
                cheapest = (cost, slot)
        prior_slot = SHOP_DONE
        if largest_recipe is not None:
            prior_slot = largest_recipe[1]
        elif next_spell is not None:
            prior_slot = next_spell
        elif cheapest is not None and (wanted is None or self.prior_rule == "greedy"):
            prior_slot = cheapest[1]
        features[prior_slot - SHOP_OFFSET, -1] = (2 / 3 if prior_slot == SHOP_DONE else 1) * self.prior_weight
        self._shop_prior_slot = prior_slot
        tags = {tag.name: count for tag, count in counts}
        self._shop_components = [_fraction(tags.get(tag, 0), 20) for tag in SHOP_TAGS]
        # Shrine purchases can edit the lists in place. Compare their contents
        # on every read, and copy them only when rebuilding the features.
        if catalogs is not None:
            catalogs = tuple(catalog.copy() for catalog in catalogs)
        if self.desc_tags:
            self._shop_upgrade_desc = upgrade_desc
            self._shop_id_hidden = shop_hidden
        self._shop_signature, self._shop_features, self._shop_slots = (signature, catalogs), features, slots

    def _info(self):
        game = self.session.game
        outcome = None
        if game.gameover:
            outcome = "death"
        elif game.victory:
            outcome = "victory"
        elif self.until_realm is not None and game.level_num >= self.until_realm:
            outcome = "clear"
        elif self._curriculum is not None and self._curriculum.ended:
            outcome = "practice_end"
        elif self._done:
            outcome = "step_limit"
        # The mask rides along in info so vector envs deliver it with the observation it belongs to.
        seed_state = getattr(game, "_seed_mode", None)
        info = {"realm": game.level_num, "turn": game.cur_level.turn_no, "steps": self._steps,
                "level_cleared": game.level_cleared, "sp": game.p1.xp, "outcome": outcome,
                "action_mask": self._mask.copy(),
                **({"seed_mode": seed_state.code} if seed_state is not None else {}),
                **({"start_spell": self.session.starting_spell} if self.start_spell is not None else {}),
                **({"forced_buys": list(self.forced_buys)} if self.forced_prob else {}),
                **(self._craft_metrics or {}),
                **(self._counts if self.build_choice or self.evaluation_metrics else {}),
                **({"bonus_buys": list(self.bonus_buys), "practice_episode": self._practice_episode}
                   if self.bonus_practice else {}),
                **({"shrine_visits": self._shrine_visits, "shrine_purchases": self._shrine_purchases}
                   if self.shrines or self.evaluation_metrics else {}),
                **({"rift_choices": self._rift_choices} if self.rift_choice else {})}
        if self.rift_reroll:
            if self._mask[REROLL_RIFTS]:
                self._reroll_available_realms.add(game.level_num)
            info.update(rift_rerolls=self._rift_rerolls, reroll_available_realms=len(self._reroll_available_realms),
                        rerolled_realms=len(game.rift_rerolls_used))
        return info

    def _hostile_fractions(self) -> list[float]:
        game, engine = self.session.game, self.session.engine
        player = game.p1
        return [_fraction(unit.cur_hp, unit.max_hp) for unit in game.cur_level.units
                if unit is not player and unit.cur_hp > 0 and engine.Level.are_hostile(player, unit)]

    def _start_realm(self) -> None:
        """Fix the enemy-term scale for the realm just entered (part of the state phi reads)."""
        self._enemy_scale = max(1, len(self._hostile_fractions()))
        self._previewed.clear()
        self._spawn_ids.clear()

    def _phi(self) -> float:
        game, engine = self.session.game, self.session.engine
        player, level = game.p1, game.cur_level
        enemies = sum(self._hostile_fractions()) / self._enemy_scale
        pickups = sum(isinstance(prop, (engine.Level.MemoryOrb, engine.Level.HeartDot)) for prop in level.props)
        return (PLAYER_POTENTIAL * _fraction(player.cur_hp, player.max_hp) - ENEMY_POTENTIAL * enemies
                - PICKUP_POTENTIAL * pickups)

    def _observation(self):
        game, engine = self.session.game, self.session.engine
        player, Level = game.p1, engine.Level
        # The GUI shows the entire current board or the chosen rift's deployment preview.
        level = game.next_level if game.deploying else game.cur_level
        board = self._observe_board(level, player, Level)
        features = np.array([_fraction(player.cur_hp, player.max_hp), game.deploying,
                             game.level_num / LAST_REALM, game.level_cleared,
                             min(1.0, player.max_hp / 200), min(1.0, player.xp / 20)], dtype=np.float32)
        spells = np.zeros(self.observation_space["spells"].shape, dtype=np.float32)
        ids = np.zeros(MAX_SPELLS, dtype=np.int64)
        for index in range(MAX_SPELLS):
            spell = spell_at(game, index)
            if spell is None:
                break
            ids[index] = self._catalog.get(spell.name, 0)
            charges = spell.get_stat("max_charges")
            spells[index] = (1.0, not game.deploying and spell.can_pay_costs(),
                             _fraction(spell.cur_charges, charges) if charges else 1.0,
                             min(1.0, spell.get_stat("range") / LEVEL_SIZE),
                             min(1.0, (spell.get_stat("radius") if hasattr(spell, "radius") else 0) / 6),
                             min(1.0, math.log1p(max(0, spell.get_stat("damage") or 0)) / math.log1p(200)),
                             bool(spell.self_target), bool(spell.target_empty))
        observation = {"board": board, "player": features, "spells": spells, "spell_ids": ids}
        if self.monster_info:
            observation.update(self._observe_units(level, player, Level.Tags))
        if self.portal_info:
            observation.update(self._observe_portals(level, player, Level))
        if self.rift_choice:
            x, y = self._chosen_rift if self._chosen_rift is not None else (-1, -1)
            observation["rift_choice"] = np.array([self._choosing_rift and
                                                   not (self.build_choice and self._shopping),
                                                   (x + 1) / LEVEL_SIZE, (y + 1) / LEVEL_SIZE], dtype=np.float32)
        if self.rift_reroll:
            rolls = getattr(game, "rift_rerolls", 0) if not (game.gameover or game.victory) else 0
            observation["rift_rerolls"] = np.array([rolls], dtype=np.float32)
        if self.build_choice:
            self._refresh_shop()
            observation["shop_items"] = self._shop_features.copy()
            state = [bool(self._shop_slots) if self.shop_anytime else self._shopping, _fraction(player.xp, 20), *self._shop_components]
            if self.observe_prior_weight:
                state.append(self.prior_weight)
            observation["shop_state"] = np.array(state, dtype=np.float32)
        if self.distance_maps:
            chosen = None
            if self.rift_choice and self._chosen_rift is not None:
                chosen = (-1, -1) if game.deploying else self._chosen_rift
            observation["distance"] = self._board_distances(board, chosen=chosen)
        if self.full_info:
            observation.update(observe_full_info(
                game, level, Level, _occupied_tiles,
                hidden_upgrades=self._hidden_upgrades if self.desc_tags else frozenset(),
                hidden_equipment=self._hidden_equipment if self.desc_tags else frozenset(),
            ))
            if self._tactical is None:
                self._tactical = TacticalOverlay()
            observation["tactical"] = self._tactical.observe(level, player, Level, self._observation_revision)
            if self.rift_choice:
                observation["rift_previews"] = (self._observe_rift_previews(game, engine)
                                                if observation["rift_choice"][0] else ())
        if self.craft_choice:
            observation.update(observe_craft(
                game, engine,
                hidden_equipment=self._hidden_equipment if self.desc_tags else frozenset(),
            ))
        if self.shrines:
            observation.update(observe_shrines(game, level, Level))
        if self.desc_tags:
            spell_id_hidden = np.zeros(MAX_SPELLS, dtype=np.bool_)
            spell_upgrade_desc = np.zeros((MAX_SPELLS, UPGRADE_SLOTS), dtype=np.int16)
            for index, spell in enumerate(player.spells[:MAX_SPELLS]):
                spell_id_hidden[index] = spell.name in self._hidden_spells
                bought = [self._desc_index.upgrade_row(spell.name, upgrade.name)
                          for upgrade in spell.spell_upgrades if game.has_upgrade(upgrade)][:UPGRADE_SLOTS]
                spell_upgrade_desc[index, :len(bought)] = bought
            equipment_desc_ids = np.zeros(MAX_EQUIPMENT, dtype=np.int16)
            for index, item in enumerate(player.equipment[:MAX_EQUIPMENT]):
                equipment_desc_ids[index] = self._desc_index.equipment_row(item.name)
            observation["spell_upgrade_desc"] = spell_upgrade_desc
            observation["equipment_desc_ids"] = equipment_desc_ids
            observation["spell_id_hidden"] = spell_id_hidden
            if self.build_choice:
                observation["upgrade_desc_ids"] = self._shop_upgrade_desc.copy()
                observation["shop_id_hidden"] = self._shop_id_hidden.copy()
        return observation

    def _observe_rift_previews(self, game, engine):
        previews = []
        tactical = TacticalOverlay()
        for x, y in open_rifts(game, engine):
            prop = game.cur_level.tiles[x][y].prop
            if prop not in self._previewed or prop.next_level is None:
                continue
            level, player, Level = prop.next_level, game.p1, engine.Level
            board = self._observe_board(level, player, Level, rift_binding=(x, y))
            fields = {"tile": y * LEVEL_SIZE + x, "board": board}
            if self.shrines:
                fields["shrine_tiles"] = observe_shrines(game, level, Level)["shrine_tiles"]
            if self.monster_info:
                fields.update(self._observe_units(level, player, Level.Tags))
            if self.distance_maps:
                fields["distance"] = self._board_distances(board, chosen=(-1, -1))
            fields.update(observe_full_info(game, level, Level, _occupied_tiles, tiles_only=True))
            fields["tactical"] = tactical.observe(level, player, Level, self._observation_revision, origin=(x, y))
            previews.append(fields)
        return tuple(previews)

    def _board_distances(self, board, *, chosen=None):
        c = _CHANNEL
        goals = np.stack([board[c["enemy"]] > 0, (board[c["rift_open"]] + board[c["rift_locked"]]) > 0,
                          (board[c["sp_orb"]] + board[c["pickup"]]) > 0])
        if chosen is not None:
            goals[1].fill(False)
            x, y = chosen
            if x >= 0:
                goals[1, y, x] = True
        walkable = (board[c["walkable"]] > 0).tobytes()
        return np.stack([_board_distance(walkable, goal.tobytes()) for goal in goals])

    def _observe_board(self, level, player, Level, *, rift_binding=None):
        if self.rift_choice and rift_binding is None:
            rift_binding = self._chosen_rift
        board = np.zeros(self.observation_space["board"].shape, dtype=np.float32)
        board[:2] = terrain_grids(level)
        for unit in level.units:
            team = "player" if unit is player else "enemy" if Level.are_hostile(player, unit) else "ally"
            channel = _CHANNEL[team]
            hp = _fraction(unit.cur_hp, unit.max_hp)
            for x, y in _occupied_tiles(level, unit):
                board[channel, y, x] = 1
                board[_CHANNEL["unit_hp"], y, x] = hp
        for prop in level.props:
            x, y = prop.x, prop.y
            if level.tiles[x][y].prop is not prop:
                continue
            if isinstance(prop, Level.Portal):
                # Once a rift is chosen the others cannot be entered: show them as locked, which is
                # how the board policy already sees rifts it should not walk into.
                closed = prop.locked or (rift_binding is not None and (x, y) != rift_binding)
                board[_CHANNEL["rift_locked" if closed else "rift_open"], y, x] = 1
            elif isinstance(prop, Level.MemoryOrb):
                board[_CHANNEL["sp_orb"], y, x] = 1
            elif not isinstance(prop, Level.Shop):
                board[_CHANNEL["pickup"], y, x] = 1
        return board

    def _observe_units(self, level, player, tags):
        ids = np.zeros((LEVEL_SIZE, LEVEL_SIZE), dtype=np.int64)
        features = np.zeros(self.observation_space["units"].shape, dtype=np.float32)
        resist_tags = tuple(getattr(tags, tag, None) for tag in DAMAGE_TAGS)
        for unit in level.units:
            if unit is player:
                continue
            unit_id = monster_id(getattr(unit, "name", ""))
            values = _unit_features(unit, resist_tags)
            for x, y in _occupied_tiles(level, unit):
                ids[y, x] = unit_id
                features[:, y, x] = values
        return {"unit_ids": ids, "units": features}

    def _spawn_id(self, factory):
        if factory is None:
            return 0
        if factory not in self._spawn_ids:
            # Examine tooltips instantiate these factories. Keep their RNG draws out of play.
            with self.session.scope():
                state = random.getstate()
                try:
                    self._spawn_ids[factory] = monster_id(getattr(factory(), "name", ""))
                finally:
                    random.setstate(state)
        return self._spawn_ids[factory]

    def _observe_portals(self, level, player, Level):
        ids = np.zeros(self.observation_space["portal_ids"].shape, dtype=np.int64)
        features = np.zeros(self.observation_space["portals"].shape, dtype=np.float32)
        for prop in level.props:
            if not isinstance(prop, Level.Portal) or prop.locked:
                continue
            params = getattr(prop, "level_gen_params", None)
            x, y = prop.x, prop.y
            ids[:, y, x] = (self._spawn_id(getattr(params, "primary_spawn", None)),
                            self._spawn_id(getattr(params, "secondary_spawn", None)))
            bosses = getattr(params, "bosses", None) or ()
            components = getattr(params, "components", None) or ()
            # Scaled to roughly [0, 1] like every other input (counts clipped).
            features[:2, y, x] = min(1.0, len(bosses) / 3), min(1.0, len(components) / 5)
            if prop in self._previewed and prop.next_level is not None:
                enemies = [unit for unit in prop.next_level.units if Level.are_hostile(player, unit)]
                features[2:, y, x] = (1, min(1.0, math.log1p(sum(unit.max_hp for unit in enemies)) / math.log1p(20000)),
                                      min(1.0, len(enemies) / 40),
                                      min(1.0, sum(bool(getattr(unit, "is_lair", False)) for unit in enemies) / 5))
        return {"portal_ids": ids, "portals": features}


def _occupied_tiles(level, unit):
    x, y = unit.x, unit.y
    radius = getattr(unit, "radius", 0)
    for tx in range(max(0, x - radius), min(LEVEL_SIZE, x + radius + 1)):
        for ty in range(max(0, y - radius), min(LEVEL_SIZE, y + radius + 1)):
            if level.tiles[tx][ty].unit is unit:
                yield tx, ty


@lru_cache(maxsize=4096)
def monster_id(name: str) -> int:
    """Stable bucket for a unit name, shared by board units and rift tooltips."""
    return 1 + zlib.crc32(name.encode("utf-8")) % (MONSTER_ID_BUCKETS - 1)


def _log_fraction(value, maximum):
    return min(1.0, math.log1p(max(0, value)) / math.log1p(maximum))


def _spell_stat(spell, name):
    getter = getattr(spell, "get_stat", None)
    value = getter(name) if callable(getter) else getattr(spell, name, 0)
    return value if isinstance(value, (int, float)) else 0


def _unit_features(unit, resist_tags):
    resists = getattr(unit, "resists", None) or {}
    spells = getattr(unit, "spells", None) or ()
    damage = max((_spell_stat(spell, "damage") for spell in spells), default=0)
    reach = max((_spell_stat(spell, "range") for spell in spells), default=0)
    return (_log_fraction(getattr(unit, "max_hp", 0) or 0, 20000),
            _log_fraction(getattr(unit, "cur_hp", 0) or 0, 20000),
            _fraction(getattr(unit, "shields", 0) or 0, 20),
            *(bool(getattr(unit, name, False)) for name in UNIT_FEATURES[3:7]),
            *(min(1.0, max(-1.0, resists.get(tag, 0) / 100)) for tag in resist_tags),
            _log_fraction(damage, 200), _fraction(reach, LEVEL_SIZE))


@lru_cache(maxsize=512)
def _board_distance(walkable, goal):
    # The two masks fully determine the result. Cache each goal independently
    # so moving enemies do not invalidate the pickup and rift maps.
    walkable = np.frombuffer(walkable, dtype=bool).reshape(LEVEL_SIZE, LEVEL_SIZE)
    goal = np.frombuffer(goal, dtype=bool).reshape(1, LEVEL_SIZE, LEVEL_SIZE)
    return distance_maps(walkable, goal)[0]


def distance_maps(walkable: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """Eight-way distance with unit movement costs and possibly unwalkable sources."""
    cost = walkable.astype(np.int32)
    result = np.empty(goals.shape, dtype=np.float32)
    unreachable = np.iinfo(np.int32).max
    for index, goal in enumerate(goals):
        if not goal.any():
            result[index].fill(FAR_DISTANCE)
            continue
        dist = np.full(walkable.shape, unreachable, dtype=np.int32)
        dist[goal] = 0
        traversable = cost.copy()
        traversable[goal] = 1
        tcod.path.dijkstra2d(dist, traversable, 1, 1, out=dist)
        np.minimum(dist, FAR_DISTANCE, out=dist)
        result[index] = dist
    return result / FAR_DISTANCE


def _distance_maps_reference(walkable: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """Multi-source breadth-first search, all goal kinds at once.

    ``walkable`` is (H, W) and ``goals`` (K, H, W), indexed [y, x]. Goal tiles are at distance 0
    whether or not they are walkable (an enemy may hover over a chasm); the search then spreads to
    the 8 neighbours through walkable tiles only, ignoring units.
    """
    distance = np.full(goals.shape, FAR_DISTANCE, dtype=np.float32)
    distance[goals] = 0
    reached, frontier, step = goals.copy(), goals.copy(), 0
    while frontier.any() and step < FAR_DISTANCE:
        step += 1
        # 3x3 dilation, done as a horizontal then a vertical 3-wide OR.
        row = frontier.copy()
        row[:, :, 1:] |= frontier[:, :, :-1]
        row[:, :, :-1] |= frontier[:, :, 1:]
        grown = row.copy()
        grown[:, 1:] |= row[:, :-1]
        grown[:, :-1] |= row[:, 1:]
        frontier = grown & walkable & ~reached
        reached |= frontier
        distance[frontier] = step
    return distance / FAR_DISTANCE


def _fraction(value, maximum) -> float:
    return min(1.0, max(0.0, value / max(1, maximum)))
