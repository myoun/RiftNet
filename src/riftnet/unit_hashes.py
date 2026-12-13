"""Optional deterministic hashes for Units created during a headless game."""

from contextlib import contextmanager
from contextvars import ContextVar

_counter = ContextVar("unit_hash_counter", default=None)


@contextmanager
def unit_hash_scope(counter):
    token = _counter.set(counter)
    try:
        yield
    finally:
        _counter.reset(token)


def install_unit_hashes(unit_type):
    # A unit's hash must remain stable even when it is inspected outside scope.
    if unit_type.__dict__.get("_riftnet_hashes_installed", False):
        return
    original_init = unit_type.__init__

    def init(unit):
        counter = _counter.get()
        if counter is not None:
            unit._riftnet_unit_hash = next(counter)
        original_init(unit)

    unit_type.__init__ = init
    unit_type.__hash__ = _unit_hash
    unit_type._riftnet_hashes_installed = True


def _unit_hash(unit):
    seeded = getattr(unit, "_seed_mode_hash", None)
    if seeded is not None:
        return seeded
    value = getattr(unit, "_riftnet_unit_hash", None)
    return object.__hash__(unit) if value is None else value
