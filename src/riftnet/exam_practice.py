"""Exam-driven practice (step 14): hand the agent items its exam shows it does not use well.

``riftnet exam`` measures, per spell/upgrade/equipment, how often a checkpoint uses the item and how
much it helps. This module reads that report, keeps the items that were unused or gave no benefit,
and (in a fraction of practice episodes) grants one of them at the realm entry the episode resumes
from, through the same engine acquisition path the exam itself uses (``exam_items.add_item``).
"""

from collections import Counter
import json
from pathlib import Path

from .adapter import cast_opportunities
from .exam_items import ExamEvents, Item, add_item

LOW_USAGE = 0.05  # a "used" item cast on fewer than this share of its opportunities still counts as unused
ATTEMPTS = 6  # candidate items tried per episode before giving up (spell slots may be full)


def select_items(report, *, low_usage=LOW_USAGE):
    """Items of an exam report that were unused, hurt, barely used, or used without a clear-rate gain."""
    try:
        rows = report["items"]
        selected = []
        for row in rows:
            if not row["paired_runs"]:
                continue  # never actually tested (every pair was skipped)
            delta = row["metrics"]["clear_rate"]["delta"]
            usage = row["usage_rate"]
            reason = None
            if row["status"] in ("unused", "hurts"):
                reason = row["status"]
            elif usage is not None and usage < low_usage:
                reason = "barely_used"
            elif row["status"] == "used" and delta is not None and delta <= 0:
                reason = "no_benefit"
            if reason is None:
                continue
            item = Item(row["kind"], row["name"], tuple(row["tags"]), row["cost"], row["spell"], row["slot"], row["tier"])
            if item.kind not in ("spell", "upgrade", "equipment") or (item.kind == "equipment" and item.tier is None):
                raise ValueError(f"unusable exam item: {row['id']}")
            selected.append((item, reason))
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Not a riftnet exam report: missing or invalid {exc}") from exc
    return selected


class ExamPractice:
    def __init__(self, items, fraction):
        if not 0 <= fraction <= 1:
            raise ValueError("exam_practice_frac must be between 0 and 1")
        if not items:
            raise ValueError("The exam report has no unused or no-benefit items to practice")
        self.items = list(items)
        self.fraction = fraction

    @classmethod
    def load(cls, path, fraction):
        try:
            report = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not valid JSON: {exc}") from exc
        return cls(select_items(report), fraction)

    def order(self, rng):
        """Candidate indices in random order (at most ATTEMPTS)."""
        return [int(i) for i in rng.permutation(len(self.items))[:ATTEMPTS]]

    def grant(self, env, index):
        """Give one item to the player. Returns (ExamUsage or None, skip reason or None)."""
        item, _ = self.items[index]
        game = env.session.game
        tracked_spells = {item.tracked_spell} if item.tracked_spell else frozenset()
        tracked_equipment = {item.name} if item.kind == "equipment" else frozenset()
        with env.session.scope():
            events = ExamEvents(env, tracked_spells, tracked_equipment)
            events.listen(game.cur_level)
            for existing in game.p1.equipment:
                if existing.name in tracked_equipment:
                    events.watch_equipment(existing)
            reason = add_item(game, item, events)
            if reason:
                events.stop()
                return None, reason
            env.session._settle()
        return ExamUsage(item, events, env), None


class ExamUsage:
    """How a granted item was used in the rest of the practice episode (all realms played)."""

    def __init__(self, item, events, env):
        self.item = item
        self.events = events
        self.env = env
        self.totals = Counter()
        self.effects = Counter()
        self.listening = True

    def _fold(self):
        key = ("spell", self.item.tracked_spell)
        for name, count in self.events.metrics.get(key, {}).items():
            self.totals[name] += count
        for counts in self.events.effects.values():
            self.effects.update(counts)

    def before(self, chosen, mask):
        game = self.env.session.game
        self.events.mark_decision(chosen, cast_opportunities(mask))
        if chosen.kind == "deploy":
            # The exam re-listens on the realm being entered and keeps per-realm metrics.
            self._fold()
            self.events.stop()
            self.events.reset_realm()
            self.events.listen(game.next_level)

    def finish(self):
        if self.listening:
            self._fold()
            self.events.stop()
            self.listening = False
        return self.summary()

    def summary(self):
        used = self.totals["casts"] > 0 or sum(self.effects.values()) > 0
        return {"id": self.item.id, "kind": self.item.kind, "opportunities": self.totals["opportunities"],
                "casts": self.totals["casts"], "effect_events": sum(self.effects.values()), "used": used}
