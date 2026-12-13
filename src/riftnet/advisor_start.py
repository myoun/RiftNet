"""Score hypothetical starting spell purchases at the current realm's input boundary."""

from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
import json
import math
import pickle
import random
from types import FunctionType

from cloudpickle import CloudPickler

from .adapter import buy_starting_spell, starting_spell_pool
from .advisor import LiveAdvisorState
from .snapshots import _SnapshotReducers
from .unit_hashes import unit_hash_scope


def load_start_stats(path):
    if path is None:
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        by_spell = report["policies"]["ppo"]["by_start_spell"]
        return {name: _mean_realm(result["mean_realm"]) for name, result in by_spell.items()}
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid starting spell stats in {path}: {exc}") from exc


def _mean_realm(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("mean_realm must be a finite number")
    return float(value)


@dataclass(frozen=True)
class StartSuggestion:
    name: str
    value: float
    mean_realm: float | None


class _StartPickler(_SnapshotReducers, CloudPickler):
    """Keep the current board and catalogs while dropping locked rift generation state."""

    def __init__(self, stream, engine):
        super().__init__(stream, engine)
        self.factories = {}

    def reducer_override(self, obj):
        reduction = self.engine_reduction(obj)
        if reduction is NotImplemented:
            return super().reducer_override(obj)
        if isinstance(obj, self.game_type):
            return (*reduction[:2], dict(reduction[2], seed=None, level_seeds={},
                                         next_level=None, prev_next_level=None))
        if isinstance(obj, self.level.Portal):
            return (*reduction[:2], dict(reduction[2], level_gen_params=None, next_level=None))
        return reduction

    def persistent_id(self, obj):
        # The engine makes thousands of equivalent defaultdict factories across its
        # catalogs. Restore these stateless lambdas from code once per clone.
        if (type(obj) is FunctionType and obj.__name__ == "<lambda>"
                and obj.__globals__ is vars(self.level)
                and not (obj.__closure__ or obj.__defaults__ or obj.__kwdefaults__ or obj.__dict__)
                and obj.__qualname__.startswith(("Level.__init__.", "Unit.__init__.",
                                                 "Buff.__init__.", "TurnSummary.__init__."))):
            code = obj.__code__
            self.factories[id(code)] = code
            return id(code)


class _StartUnpickler(pickle.Unpickler):
    def __init__(self, payload, factories, engine):
        super().__init__(BytesIO(payload))
        self.factories = {key: FunctionType(code, vars(engine.Level)) for key, code in factories.items()}

    def persistent_load(self, key):
        return self.factories[key]


@contextmanager
def _game_random(state=None):
    before = random.getstate()
    try:
        if state is not None:
            random.setstate(state)
        with unit_hash_scope(None):
            yield before
    finally:
        random.setstate(before)


def rank_starting_spells(game, engine, policy, stats=None, *, prior_weight=None):
    """Yield between short UI-thread steps. Return the ranking when exhausted."""
    with _game_random() as state:
        names = starting_spell_pool(game)
        stream = BytesIO()
        pickler = _StartPickler(stream, engine)
        pickler.dump(game)
        payload, factories = stream.getvalue(), pickler.factories
        del stream, pickler
    yield

    results = []
    for name in names:
        # Each clone owns its per-object RNGs and starts with the same global RNG state.
        with _game_random(state):
            clone = _StartUnpickler(payload, factories, engine).load()
        yield
        with _game_random(state):
            buy_starting_spell(clone, engine, name)
            obs, mask = LiveAdvisorState(clone, engine, policy.model, prior_weight=prior_weight).snapshot()
            _, value, *long = policy.predict(obs, mask)
            score = (long[0] if long else value).item()
        results.append(StartSuggestion(name, score, stats.get(name) if stats is not None else None))
        del clone
        yield
    return tuple(sorted(results, key=lambda entry: entry.value, reverse=True))
