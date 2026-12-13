"""Snapshots of a game at a realm entry (the first player input after deploying), for curriculum practice and the exam bank."""

from copyreg import __newobj__
from functools import cache
from io import BytesIO
import pickle
import sys

import dill

from .unit_hashes import unit_hash_scope


# Values with references into the game must travel through the same pickle as the game.
EPISODE_FIELDS = (
    "_steps", "_realm_steps", "_done", "_enemy_scale", "_potential", "_mask",
    "forced_buys", "_forced_remaining", "bonus_buys", "_practice_episode", "_practice_pending",
    "_shrine_visits", "_shrine_purchases", "_craft_metrics", "_counts", "auto_buys",
    "_shopping", "_shop_actions", "prior_weight", "_rift_choices", "_chosen_rift",
    "_choosing_rift", "_previewed", "_spawn_ids", "_rift_rerolls", "_reroll_available_realms",
)


@cache
def miniboss_names():
    # On this engine build all 44 factories construct units without advancing the RNG.
    # Do not count these inspection units against a pinned game's hash sequence.
    from RareMonsters import minibosses

    with unit_hash_scope(None):
        return frozenset(factory().name for factory, *_ in minibosses)


def _engine_tag(name):
    from Level import Tags

    return Tags.lookup[name]


class _SnapshotReducers:
    def __init__(self, stream, engine):
        super().__init__(stream, protocol=dill.HIGHEST_PROTOCOL)
        self.level = engine.Level
        self.game_type = engine.Game
        self.tags = {id(tag): tag.name for tag in self.level.Tags}

    def engine_reduction(self, obj):
        level = self.level
        if isinstance(obj, self.game_type):
            # Keep both live catalogs and the original slot tables, preserving aliases to
            # owned spells, shrine offers and craft selections. No Game.on_loaded is needed.
            state = vars(obj)
        elif isinstance(obj, level.Level):
            state = obj.__getstate__()
            state.update(event_manager=obj.event_manager, turn_summary=obj.turn_summary)
        elif isinstance(obj, level.Unit):
            state = dict(vars(obj), Anim=None, Transform_Anim=None, prev_transform_anim=None)
        elif isinstance(obj, level.Tile):
            state = dict(vars(obj), sprites=None)
        elif isinstance(obj, level.Prop):
            state = obj.__getstate__()
        elif id(obj) in self.tags:
            # Canonical tags are shared game definitions and the engine compares some by identity.
            return _engine_tag, (self.tags[id(obj)],)
        else:
            return NotImplemented
        # The stock Unit, Tile and Prop reducers clear animation data on the live object.
        return __newobj__, (type(obj),), state


class _SnapshotPickler(_SnapshotReducers, dill.Pickler):
    reducer_override = _SnapshotReducers.engine_reduction


def _restore_input_boundary(game, turn_units):
    level = game.cur_level
    # The turn iterator is paused just before the wizard's first action. Recreate that
    # yield with the original roster, without rerunning the already-applied turn prefix.
    temporary = dict(units=turn_units, clouds=[], damage_instances={}, log=lambda _: None,
                     turn_no=level.turn_no - 1)
    state = {key: vars(level)[key] for key in temporary if key in vars(level)}
    state["cast_chain_cap_hit"] = level.cast_chain_cap_hit
    pre_advance = vars(game.p1).get("pre_advance")
    vars(level).update(temporary)
    try:
        game.p1.pre_advance = lambda: None
        level.turns = level.iter_frame()
        next(level.turns)
    finally:
        del game.p1.pre_advance
        if pre_advance is not None:
            game.p1.pre_advance = pre_advance
        vars(level).pop("log")
        vars(level).update(state)


class FastSnapshot:
    """An in-memory snapshot made with the C pickler (about 12x faster than dill's).

    Same state as the dill payload, but only valid inside the process that made it: the engine's
    thousands of stateless ``defaultdict`` lambdas are replaced by references to their code objects,
    which this object keeps. Used for the curriculum buffers; the exam bank keeps dill payloads on disk.
    """

    def __init__(self, data, factories):
        self.data, self.factories = data, factories

    def __len__(self):
        return len(self.data)

    def load(self, engine):
        return _FastUnpickler(self.data, self.factories, engine).load()


def _fast_pickler():
    from types import FunctionType

    from cloudpickle import CloudPickler

    class _FastPickler(_SnapshotReducers, CloudPickler):
        def __init__(self, stream, engine):
            super().__init__(stream, engine)
            self.factories = {}

        def reducer_override(self, obj):
            reduction = self.engine_reduction(obj)
            return super().reducer_override(obj) if reduction is NotImplemented else reduction

        def persistent_id(self, obj):
            if (type(obj) is FunctionType and obj.__name__ == "<lambda>"
                    and obj.__globals__ is vars(self.level)
                    and not (obj.__closure__ or obj.__defaults__ or obj.__kwdefaults__ or obj.__dict__)
                    and obj.__qualname__.startswith(("Level.__init__.", "Unit.__init__.",
                                                     "Buff.__init__.", "TurnSummary.__init__."))):
                code = obj.__code__
                self.factories[id(code)] = code
                return id(code)

    return _FastPickler


class _FastUnpickler(pickle.Unpickler):
    def __init__(self, data, factories, engine):
        from types import FunctionType

        super().__init__(BytesIO(data))
        self.factories = {key: FunctionType(code, vars(engine.Level)) for key, code in factories.items()}

    def persistent_load(self, key):
        return self.factories[key]


def snapshot_entry(env, *, fast=False):
    session = env.session
    game = session.game
    frame = game.cur_level.turns.gi_frame.f_locals
    if frame.get("unit") is not game.p1 or not frame.get("is_player_turn"):
        raise RuntimeError("Snapshot requires a player input boundary after deployment")
    fields = {key: vars(env)[key] for key in EPISODE_FIELDS if key in vars(env)}
    stream = BytesIO()
    state = (game, frame["turn_units"], fields, session.starting_spell, session._unit_hash_counter)
    if fast:
        pickler = _fast_pickler()(stream, session.engine)
        pickler.dump(state)
        return FastSnapshot(stream.getvalue(), pickler.factories)
    _SnapshotPickler(stream, session.engine).dump(state)
    return stream.getvalue()


def restore_entry(env, payload):
    session = env.session
    with session.scope():
        if isinstance(payload, FastSnapshot):
            game, turn_units, fields, starting_spell, counter = payload.load(session.engine)
        else:
            if b"SeedMode" in payload and "mods.SeedMode.SeedMode" not in sys.modules:
                from .adapter import _load_engine
                from .seed_mode import load_seed_mode

                _load_engine(session.installation)
                load_seed_mode()
            game, turn_units, fields, starting_spell, counter = dill.loads(payload)
        _restore_input_boundary(game, turn_units)
    session.game = game
    session.starting_spell = starting_spell
    session._unit_hash_counter = counter
    vars(env).update(fields)
    if env.build_choice:
        env._shop_signature = None
