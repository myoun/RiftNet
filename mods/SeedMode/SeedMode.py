"""Rift Wizard 3 Seed Mode entry point and headless API."""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from functools import wraps
from hashlib import blake2b
import importlib
import random
import secrets
import sys
from types import SimpleNamespace
import unicodedata

import Game
import Equipment
import FinalBosses
import Level
import LevelGen
import LevelRewards
import Spells
import SteamAdapter
import Vaults


ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
CODE_LENGTH = 10

_active = ContextVar("seed_mode_game", default=None)
_random_owner = ContextVar("seed_mode_random_owner", default=None)
_unit_ids = ContextVar("seed_mode_unit_ids", default=None)
_start = ContextVar("seed_mode_start", default=None)
_children = ContextVar("seed_mode_children", default=None)
_loss_settings = ContextVar("seed_mode_loss_settings", default=None)
_reward_context = ContextVar("seed_mode_reward_context", default=None)


def _derive(*parts):
    digest = blake2b(digest_size=16, person=b"RW3 Seed Mode 1")
    for part in parts:
        encoded = str(part).encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
    return int.from_bytes(digest.digest(), "big")


def canonical_seed(seed=None):
    """Turn text into a shareable seed code. Existing codes round-trip."""
    value = "" if seed is None else unicodedata.normalize("NFC", str(seed)).strip()
    upper = value.upper()
    if len(upper) == CODE_LENGTH and all(char in ALPHABET for char in upper):
        return upper
    if not value:
        return "".join(secrets.choice(ALPHABET) for _ in range(CODE_LENGTH))
    number = _derive("text", value)
    return "".join(ALPHABET[(number >> (5 * shift)) & 31] for shift in reversed(range(CODE_LENGTH)))


class SeedState:
    def __init__(self, code, achievements=False, show_seed=False):
        self.code = code
        self.achievements = achievements
        self.show_seed = show_seed
        self.combat_realm = 0
        self.combat = None
        self.combat_ids = None
        self.rerolls = {}
        self.events = {}
        self.baseline_rewards = None
        self.enter_realm(1)

    def enter_realm(self, realm):
        if self.combat_realm == realm:
            return
        self.combat_realm = realm
        self.combat = random.Random(_derive(self.code, realm, "combat"))
        self.combat_ids = _id_sequence(self.code, realm, "combat")

    def event(self, key):
        index = self.events.get(key, 0)
        self.events[key] = index + 1
        return index

    def __getstate__(self):
        state = self.__dict__.copy()
        state["baseline_rewards"] = None
        return state


def seed_state(game):
    return getattr(game, "_seed_mode", None)


def _id_sequence(*key):
    return [(_derive(*key, "units") & ((1 << 43) - 1)) << 20]


@contextmanager
def _scope(state, rng, ids):
    # Engine modules and several function defaults capture the standard random module.
    # Swapping its state covers those call sites too and restores the caller's stream.
    if _random_owner.get() is rng:
        yield
        return
    before = random.getstate()
    active_token = _active.set(state)
    rng_token = _random_owner.set(rng)
    id_token = _unit_ids.set(ids)
    random.setstate(rng.getstate())
    try:
        yield
    finally:
        rng.setstate(random.getstate())
        random.setstate(before)
        _unit_ids.reset(id_token)
        _random_owner.reset(rng_token)
        _active.reset(active_token)


def _world(state, *key):
    return _scope(state, random.Random(_derive(state.code, *key)), _id_sequence(state.code, *key))


def _combat(state):
    return _scope(state, state.combat, state.combat_ids)


class ChildBatch:
    """Allocate child slots together so previews and runtime events cannot take one."""

    def __init__(self, generator, realm, purpose, index=0):
        self.generator = generator
        self.realm = realm
        self.purpose = purpose
        self.index = index
        self.slot = 0
        self.bosses = set()

    def next_key(self, difficulty, forced_tag):
        slot = self.slot
        self.slot += 1
        return self.realm, self.purpose, self.index, slot, difficulty, getattr(forced_tag, "name", "")


@contextmanager
def _child_batch(batch):
    token = _children.set(batch)
    try:
        yield
    finally:
        _children.reset(token)


def _patch(owner, name, wrapper):
    original = getattr(owner, name)
    setattr(owner, name, wraps(original)(wrapper(original)))


def start_seeded_game(seed=None, *, save_enabled=False, achievements=False, show_seed=False):
    """Start a normal game with the same world and combat seed as the native menu."""
    state = SeedState(canonical_seed(seed), achievements=achievements, show_seed=show_seed)
    with requesting_start(state):
        return Game.Game(seed=_derive(state.code, "game"), save_enabled=save_enabled)


@contextmanager
def requesting_start(state):
    token = _start.set(state)
    try:
        yield
    finally:
        _start.reset(token)


@contextmanager
def recording_loss_for(state):
    token = _loss_settings.set(state)
    try:
        yield
    finally:
        _loss_settings.reset(token)


def saved_run_state():
    if not Game.can_continue_game():
        return None
    from pathlib import Path

    newest = max(Path("saves").iterdir(), key=lambda path: Game.safe_int(path.name))
    try:
        with (newest / "game.dat").open("rb") as save:
            return seed_state(Game.pickle.load(save))
    except (OSError, EOFError, Game.pickle.UnpicklingError, ImportError, AttributeError):
        return None


def _game_init(original):
    def init(game, *args, **kwargs):
        state = _start.get()
        if state is None:
            return original(game, *args, **kwargs)
        game._seed_mode = state
        kwargs["seed"] = _derive(state.code, "game")
        with requesting_start(None), _world(state, 1, "game"):
            return original(game, *args, **kwargs)
    return init


def _game_operation(original):
    def run(game, *args, **kwargs):
        state = seed_state(game)
        if state is None:
            return original(game, *args, **kwargs)
        with _combat(state):
            return original(game, *args, **kwargs)
    return run


def _on_loaded(original):
    def load(game, *args, **kwargs):
        state = seed_state(game)
        if state is None:
            return original(game, *args, **kwargs)
        with _world(state, game.level_num, "load catalogs"):
            return original(game, *args, **kwargs)
    return load


def _deploy(original):
    def deploy(game, x, y):
        state = seed_state(game)
        if state is None or not game.deploying or not game.next_level.can_stand(x, y, game.p1):
            return original(game, x, y)
        state.enter_realm(game.level_num + 1)
        with _combat(state):
            return original(game, x, y)
    return deploy


def _seeds(original):
    def get(game, difficulty):
        state = seed_state(game)
        if state is None:
            return original(game, difficulty)
        return [random.Random(_derive(state.code, difficulty, slot, "level seed")).random()
                for slot in range(12 if difficulty <= 25 else 10)]
    return get


def _generator_init(original):
    def init(generator, difficulty, game=None, seed=None, corrupted=False, forced_tag=None):
        state = seed_state(game)
        if state is None:
            return original(generator, difficulty, game, seed, corrupted, forced_tag)
        key = getattr(generator, "_seed_mode_key", None)
        if key is None:
            batch = _children.get()
            if batch is not None and isinstance(batch.generator, Vaults.VaultParams):
                key = batch.generator._seed_mode_key
                batch.generator = generator
            else:
                key = (difficulty, "initial" if difficulty == 1 else "direct", 0, 0, difficulty, "")
            generator._seed_mode_key = key
        generator._seed_mode_realm = key[0]
        biomes = [(biome, biome.chasm_type) for biome in LevelGen.all_biomes]
        with _world(state, *key, "monsters and metadata"):
            try:
                original(generator, difficulty, game, _derive(state.code, *key, "level"),
                         corrupted, forced_tag)
                generator.biome = copy(generator.biome)
            finally:
                for biome, chasm in biomes:
                    biome.chasm_type = chasm
        generator.reward_seed = _derive(state.code, *key, "reward selection")
    return init


def _make_child(original):
    def make(parent, difficulty=None, forced_tag=None):
        state = seed_state(parent.game)
        if state is None:
            return original(parent, difficulty, forced_tag)
        difficulty = difficulty or parent.difficulty + 1
        batch = _children.get()
        if batch is None or batch.generator is not parent:
            realm = parent._seed_mode_realm
            event = state.event((realm, "extra rift"))
            batch = ChildBatch(parent, realm + 1, "extra rift", event)
        key = batch.next_key(difficulty, forced_tag)
        child = LevelGen.LevelGenerator.__new__(LevelGen.LevelGenerator)
        child._seed_mode_key = key
        with _child_batch(batch):
            child.__init__(difficulty, parent.game, forced_tag=forced_tag)
        return child
    return make


def _make_level(original):
    def make(generator, *args, **kwargs):
        state = seed_state(generator.game)
        if state is None:
            return original(generator, *args, **kwargs)
        if generator.level is not None:
            return generator.level
        key = generator._seed_mode_key
        batch = ChildBatch(generator, generator._seed_mode_realm + 1, "rift")
        with _world(state, *key, "terrain and population"), _child_batch(batch):
            level = original(generator, *args, **kwargs)
        level._seed_mode_key = key
        level.random = random.Random(_derive(state.code, generator._seed_mode_realm, "realm AI"))
        return level
    return make


def _boss_roll(original):
    def roll(prng, game=None):
        state = seed_state(game)
        if state is None:
            return original(prng, game)
        # Vanilla rule: a final boss that was already rolled this run is not rolled again until
        # all of them were. Rolls are keyed by reroll number, so each batch excludes exactly
        # the bosses offered by the earlier rerolls of this seed, whatever else happened.
        batch = _children.get()
        realm = batch.realm if batch is not None else Level.LAST_LEVEL - 1
        if batch is not None and batch.purpose in ("rift", "reroll"):
            index = batch.index
        else:
            index = state.rerolls.get(realm - 1, 0)
        options = list(FinalBosses.final_bosses)
        picks = []
        for step in range(index + 1):
            pool = [boss for boss in options if boss not in picks]
            if not picks or not pool:
                pool = options
            picks.append(random.Random(_derive(state.code, realm, "final boss", step)).choice(pool))
        unit = picks[-1]()
        unit.is_boss = True
        game.rolled_final_bosses.add(picks[-1])
        return unit
    return roll


def _keyed_roll(original):
    """Vanilla reward odds, but stable when the player's state changes which rewards are eligible.

    Vanilla draws once from the weights of the *eligible* rewards, so a different spell count or
    companion count reshuffles the whole outcome. Here the seed fixes an endless sequence of
    draws from the full table and the realm gets the first one that is eligible for the current
    player. The probability of each reward is exactly the vanilla one (its weight among the
    eligible rewards); the difference is that players with the same eligible reward on top of
    that sequence get the same reward. Eligibility rules themselves are untouched.
    """
    def roll(level, prng=None, player=None, forced=None, reward_options=None):
        context = _reward_context.get()
        if context is None or forced is not None:
            return original(level, prng, player, forced, reward_options)
        state, key = context
        options = LevelRewards.reward_table if reward_options is None else reward_options
        pool = [o for o in options if o[1] is not None and (o[2] is None or level >= o[2])]
        eligible = {}

        def allowed(option):
            name = option[4]
            if name not in eligible:
                check = option[3]
                eligible[name] = check is None or bool(check(
                    level, random.Random(_derive(state.code, *key, "eligibility", name)), player))
            return eligible[name]

        if not pool or not any(allowed(option) for option in pool):
            return None
        draws = random.Random(_derive(state.code, *key, "reward pick"))
        weights = [o[1] for o in pool]
        while True:
            pick = draws.choices(pool, weights=weights)[0]
            if allowed(pick):
                factory = _keyed_scroll(state, key) if pick[0] is LevelRewards.scroll else pick[0]
                return factory(level, prng, player)
    return roll


def _keyed_scroll(state, key):
    def scroll(level, prng=random, player=None):
        if player is None:
            return LevelRewards.scroll(level, prng, player)
        # Vanilla offers four spells in the realm's level band that the player does not own.
        # Shuffle the whole band first (independent of ownership) and then drop owned spells,
        # so identical ownership gives identical offers and different ownership only removes
        # or backfills entries, exactly where vanilla would.
        mod = level // 6
        band = [spell for spell in player.game.all_player_spells if 2 + mod <= spell.level <= 4 + mod]
        random.Random(_derive(state.code, *key, "scroll order")).shuffle(band)
        unowned = [spell for spell in band if not player.get_spell(type(spell))]
        offers = SimpleNamespace(all_player_spells=unowned[:4])
        proxy = SimpleNamespace(game=offers, get_spell=lambda _type: None)
        return LevelRewards.scroll(level, random.Random(_derive(state.code, *key, "scroll shop")), proxy)
    return scroll


def _materialize_reward(original):
    def materialize(generator, player=None):
        game = generator.game
        state = seed_state(game)
        if state is None or generator.reward_materialized:
            return original(generator, player)
        with _world(state, *generator._seed_mode_key, "reward contents"):
            token = _reward_context.set((state, generator._seed_mode_key))
            try:
                reward = original(generator, player)
            finally:
                _reward_context.reset(token)
            if isinstance(reward, Vaults.VaultPortal):
                params = reward.level_gen_params
                params._seed_mode_realm = generator._seed_mode_realm + 1
                params._seed_mode_key = (params._seed_mode_realm, "vault", *generator._seed_mode_key)
                params.level_id = params.vault.metadata.get(
                    "level_id", _derive(state.code, *params._seed_mode_key, "id") & 0xFFFFFFFF
                )
            return reward
    return materialize


def _vault_params(original):
    def init(params, game, difficulty, vault, rng=None):
        state = seed_state(game)
        if state is None:
            return original(params, game, difficulty, vault, rng)
        realm = getattr(game, "level_num", difficulty - 1) + 1
        params._seed_mode_realm = realm
        params._seed_mode_key = (realm, "vault", difficulty, vault.id)
        original(params, game, difficulty, vault, rng or random.Random(_derive(state.code, *params._seed_mode_key)))
        params.level_id = vault.metadata.get("level_id", _derive(state.code, *params._seed_mode_key) & 0xFFFFFFFF)
    return init


def _vault_roll(original):
    def make(game, difficulty, vault=None, table=None, rng=None):
        state = seed_state(game)
        if state is not None and rng is None:
            realm = getattr(game, "level_num", difficulty)
            rng = random.Random(_derive(state.code, realm, difficulty, "vault roll"))
        return original(game, difficulty, vault, table, rng)
    return make


def _vault_level(original):
    def make(params):
        state = seed_state(params.game)
        if state is None or params.level is not None:
            return original(params)
        key = params._seed_mode_key
        with _world(state, *key, "vault contents"), _child_batch(ChildBatch(
            params, params._seed_mode_realm + 1, "rift"
        )):
            # The native builder creates an inner LevelGenerator for terrain helpers
            # and the vault's scripted exits.
            level = original(params)
        level._seed_mode_key = key
        level.random = random.Random(_derive(state.code, params._seed_mode_realm, "realm AI"))
        return level
    return make


def _reroll(original):
    def reroll(game):
        state = seed_state(game)
        if state is None:
            return original(game)
        if not getattr(game, "rift_rerolls", 0):
            return
        realm, level = game.level_num, game.cur_level
        index = state.rerolls.get(realm, 0) + 1
        state.rerolls[realm] = index
        game.rift_rerolls -= 1
        game.rift_rerolls_used.add(realm)
        with _world(state, realm, "reroll event", index):
            level.event_manager.raise_event(Level.EventOnReroll(level))
        removed = 0
        for portal in [prop for prop in level.props if isinstance(prop, Level.Portal)]:
            level.show_effect(portal.x, portal.y, Level.Tags.Translocation)
            level.remove_prop(portal)
            removed += 1
        batch = ChildBatch(level.gen_params, realm + 1, "reroll", index)
        with _world(state, realm, "reroll placement", index), _child_batch(batch):
            placements = [tile for tile in level.iter_tiles() if tile.can_walk and tile.prop is None]
            random.shuffle(placements)
            # Vanilla rule: as many rifts come back as were removed (at least one). The
            # offers themselves are keyed by slot, so slot k is the same whatever the count is.
            count = max(removed, 1)
            placed = 0
            for tile in placements:
                if not level.find_path(game.p1, Level.Point(tile.x, tile.y), game.p1,
                                       pythonize=True, unit_penalty=0):
                    continue
                level.add_portal(Level.Portal(level.gen_params.make_child_generator()),
                                 tile.x, tile.y, locked=False)
                placed += 1
                if placed == count:
                    return
            if placed == 0:
                level.portal_mercy()
    return reroll


def _mercy(original):
    def mercy(level):
        state = seed_state(getattr(level.gen_params, "game", None))
        if state is None or _children.get() is not None:
            return original(level)
        realm = level.gen_params._seed_mode_realm
        with _world(state, realm, "mercy placement"), _child_batch(
            ChildBatch(level.gen_params, realm + 1, "mercy")
        ):
            return original(level)
    return mercy


def _prop_event(original):
    def interact(prop, player, *args, **kwargs):
        state = seed_state(getattr(player, "game", None))
        key = getattr(getattr(prop, "level", None), "_seed_mode_key", None)
        if state is None or key is None:
            return original(prop, player, *args, **kwargs)
        event = (*key, "prop", type(prop).__name__, prop.x, prop.y)
        with _world(state, *event, state.event(event)):
            return original(prop, player, *args, **kwargs)
    return interact


def _equipment_rift(original):
    def complete(item, level):
        game = getattr(item.owner, "game", None)
        state = seed_state(game)
        if state is None:
            return original(item, level)
        parent = item.owner.level.gen_params
        realm = parent._seed_mode_realm
        purpose = item.name
        key = (realm, "equipment rift", purpose)
        index = state.event(key)
        with _world(state, *key, index), _child_batch(ChildBatch(parent, realm + 1, purpose, index)):
            return original(item, level)
    return complete


@contextmanager
def portal_preview(portal):
    params = getattr(portal, "level_gen_params", None)
    state = seed_state(getattr(params, "game", None))
    if state is None:
        yield
    else:
        with _world(state, *params._seed_mode_key, "preview"):
            yield


def _portal_tooltip(original):
    def examine(portal):
        with portal_preview(portal):
            return original(portal)
    return examine


def _turn_choice(spell, purpose, options):
    caster = spell.caster
    state = seed_state(getattr(caster, "game", None)) or _active.get()
    if state is None or getattr(caster, "level", None) is None:
        return None
    level = caster.level
    names = ",".join(option.__name__ for option in options)
    rng = random.Random(_derive(state.code, state.combat_realm, level.turn_no,
                                hash(caster), purpose, names))
    return rng.choice(options)


def _preview_knight(original):
    def choose(spell, base=None):
        if spell.caster is None or not spell.caster.is_player_controlled:
            return original(spell, base)
        options = spell.knight_types if base is None else base
        return _turn_choice(spell, "knight", options) or original(spell, base)
    return choose


def _preview_slime(original):
    def choose(spell):
        return _turn_choice(spell, "slime ammo", Spells.slime_types) or original(spell)
    return choose


def _amalgamate(original):
    def cast(spell, x, y):
        caster = spell.caster
        target = caster.level.get_unit_at(x, y) if _active.get() is not None else None
        if target is None:
            yield from original(spell, x, y)
            return
        count = len(target.tags)
        yield from original(spell, x, y)
        # The engine appends tags from a set whose hashes include salted names.
        target.tags[count:] = sorted(target.tags[count:], key=lambda tag: tag.name)
    return cast


def _unit_init(original):
    def init(unit, *args, **kwargs):
        sequence = _unit_ids.get()
        if sequence is not None:
            unit._seed_mode_hash = sequence[0]
            sequence[0] += 1
        return original(unit, *args, **kwargs)
    return init


def _unit_hash(original):
    def hash_unit(unit):
        value = getattr(unit, "_seed_mode_hash", None)
        return value if value is not None else original(unit)
    return hash_unit


def _level_advance(original):
    def advance(level, *args, **kwargs):
        state = seed_state(getattr(level.player_unit, "game", None))
        if state is None:
            return original(level, *args, **kwargs)
        # The native wall-clock time slice is a rendering yield. Yielding there
        # also lets Game.check_triggers run mid-turn, so keep it deterministic
        # rather than wall-clock, while still yielding once the player dies (or
        # after a fixed unit budget) so iter_frame cannot spin forever on death.
        calls = 0

        def deterministic_time():
            nonlocal calls
            calls += 1
            if calls == 1:
                return 0.0
            if level.player_unit.cur_hp <= 0 or not level.player_unit.is_alive() or calls > 64:
                return max(Level.MAX_ADVANCE_TIME, 0.0) + 1.0
            return 0.0

        clock = Level.time
        Level.time = SimpleNamespace(time=deterministic_time)
        try:
            with _combat(state):
                return original(level, *args, **kwargs)
        finally:
            Level.time = clock
    return advance


def _named_record(name):
    # The headless Steam stub exposes dynamically named attributes via __getattr__.
    def wrap(original):
        def record(*args, **kwargs):
            state = (_loss_settings.get() or _active.get()) if name == "record_loss" else _active.get()
            if state is None or state.achievements:
                return original(*args, **kwargs)
            return (set(), set()) if name == "record_win" else False
        return record
    return wrap


def install_engine():
    if getattr(Game.Game, "_seed_mode_installed", False):
        return
    _patch(Game.Game, "__init__", _game_init)
    _patch(Game.Game, "on_loaded", _on_loaded)
    _patch(Game.Game, "try_deploy", _deploy)
    _patch(Game.Game, "get_seeds", _seeds)
    _patch(Game.Game, "try_reroll_rifts", _reroll)
    for name in ("advance", "check_triggers", "enter_portal", "try_move", "try_cast", "try_pass",
                 "try_shop", "buy_upgrade", "finalize_level", "finalize_save",
                 "record_final_boss_achievements", "unlock_bestiary", "record_spell_purchased",
                 "record_equipment_crafted", "record_run_achievements", "record_turn_damage_achievement",
                 "record_level_achievements"):
        _patch(Game.Game, name, _game_operation)
    _patch(LevelGen.LevelGenerator, "__init__", _generator_init)
    _patch(LevelGen.LevelGenerator, "make_child_generator", _make_child)
    _patch(LevelGen.LevelGenerator, "make_level", _make_level)
    _patch(LevelGen.LevelGenerator, "materialize_reward", _materialize_reward)
    _patch(LevelGen, "roll_final_boss", _boss_roll)
    _patch(LevelGen, "roll_level_reward", _keyed_roll)
    _patch(Vaults.VaultParams, "__init__", _vault_params)
    _patch(Vaults.VaultParams, "make_level", _vault_level)
    _patch(Vaults.VaultParams, "make_child_generator", _make_child)
    _patch(Vaults, "make_vault_params", _vault_roll)
    _patch(Level.Level, "portal_mercy", _mercy)
    _patch(Level.Level, "advance", _level_advance)
    _patch(Level.Portal, "get_extra_examine_tooltips", _portal_tooltip)
    _patch(Vaults.VaultPortal, "get_extra_examine_tooltips", _portal_tooltip)
    _patch(Level.Unit, "__init__", _unit_init)
    _patch(Level.Unit, "__hash__", _unit_hash)
    _patch(Spells.SummonKnights, "get_deterministic_random_knight_constructor", _preview_knight)
    _patch(Spells.BouncingSlimeball, "get_deterministic_slime_constructor", _preview_slime)
    _patch(Spells.AmalgamateSlime, "cast", _amalgamate)
    for prop, action in ((Level.ComponentPickup, "on_player_enter"),
                           (LevelRewards.ShrineOfPerfection, "on_player_enter"),
                           (LevelRewards.ShrineOfKnowledge, "buy"),
                           (LevelRewards.EvolutionShop, "buy"), (LevelRewards.DissolutionShop, "buy"),
                           (LevelRewards.SpellGraftShrine, "buy")):
        _patch(prop, action, _prop_event)
    for item in (Equipment.RiftKeyStaff, Equipment.RechargeOnKillEquipment):
        _patch(item, "on_complete", _equipment_rift)
    recording = {"unlock_achievement", "unlock_bestiary", "record_loss", "record_win",
                 "record_realm_reached", "record_purchase", "record_reroll_count", "record_end_sp",
                 "record_damage_dealt", "record_level_turns", "record_level_damage_sources",
                 "record_level_20_boss_victory", "record_vault_complete", "record_cast_chain_cap",
                 "record_flying_daggers", "record_final_boss_friendship", "record_final_boss_mutual_death"}
    for name in recording:
        _patch(SteamAdapter, name, _named_record(name))
    Game.Game._seed_mode_installed = True


def install_view(module):
    importlib.import_module(".ui", __package__).install(module, sys.modules[__name__])


install_engine()
for _name in ("RiftWizard3", "__main__"):
    _ui = sys.modules.get(_name)
    if getattr(_ui, "PyGameView", None) is not None:
        install_view(_ui)
        break
