"""Prioritized realm practice (step 14): resume from saved realm entries, PLR style.

Two halves. ``CurriculumPractice`` lives in each actor's env: per-realm buffers of realm-entry
snapshots (the step-11 snapshot machinery of ``boss_practice``) and the choice of what to restore.
``CurriculumStats`` lives in the trainer: it sees every finished episode and every learner
advantage, scores each realm, and publishes sampling weights that the actors read at each reset.
"""

from collections import Counter, deque

import numpy as np

from .snapshots import restore_entry, snapshot_entry

LAST_REALM = 21  # env.LAST_REALM (not imported: env imports this module lazily)
MAX_PRACTICE = 0.6  # at least 40% of episodes stay full games from realm 1
CAPACITY_PER_REALM = 2
CAPTURE_REFRESH = 0.1  # capture probability per realm entry once that realm's buffer is full
DEFAULT_SPAN = 2  # realms played per practice episode: the snapshot realm and the next one


def clamp_probability(probability):
    return min(float(probability), MAX_PRACTICE)


class CurriculumPractice:
    """Per-realm snapshot buffers plus the bookkeeping of one episode's realm visits."""

    def __init__(self, probability, span=DEFAULT_SPAN, capacity=CAPACITY_PER_REALM, refresh=CAPTURE_REFRESH):
        if span < 1:
            raise ValueError("curriculum span must be positive")
        self.probability = probability
        self.span = span
        self.capacity = capacity
        self.refresh = refresh
        self.snapshots = {}  # realm -> deque of payloads
        self.weights = None  # shared per-realm sampling weights (trainer writes, index = realm)
        self.capture_stats = self.restore_seconds = None
        self.begin()

    def begin(self, realm=None):
        self.is_practice = realm is not None
        self.start_realm = realm
        self.visits = {}  # realm -> cleared; only realms whose outcome is decided are reported
        self.ended = False

    @property
    def end_realm(self):
        return None if self.start_realm is None else self.start_realm + self.span

    def available(self):
        return any(self.snapshots.values())

    def on_step(self, game, entered):
        """Track realm visits; return whether this entry should be considered for capture."""
        realm = game.level_num
        if entered:
            self.visits.setdefault(realm, False)
        if game.level_cleared:
            self.visits[realm] = True
        return bool(entered) and realm >= 2

    def reaches_span(self, game):
        return self.is_practice and game.level_num >= self.end_realm

    def finish(self, game):
        """Called once the episode is over. A realm entered at the span's end was never played."""
        if self.is_practice and game.level_num >= self.end_realm and not game.gameover and not game.victory:
            self.visits.pop(game.level_num, None)
            self.ended = True

    def wants_capture(self, realm, rng):
        buffer = self.snapshots.get(realm)
        return buffer is None or len(buffer) < self.capacity or rng.random() < self.refresh

    def capture(self, env):
        realm = env.session.game.level_num
        from time import perf_counter

        started = perf_counter()
        payload = snapshot_entry(env, fast=True)
        buffer = self.snapshots.setdefault(realm, deque(maxlen=self.capacity))
        buffer.append(payload)
        self.capture_stats = (realm, len(payload), perf_counter() - started)

    def choose(self, rng):
        """Pick a (realm, payload): realm by the trainer's weights among realms held here."""
        realms = sorted(realm for realm, buffer in self.snapshots.items() if buffer)
        weights = np.zeros(len(realms))
        shared = self.weights
        if shared is not None:
            weights = np.array([max(0.0, float(shared[realm])) if realm < len(shared) else 0.0
                                for realm in realms])
        if not weights.sum() > 0:
            weights = np.ones(len(realms))
        realm = realms[int(rng.choice(len(realms), p=weights / weights.sum()))]
        buffer = self.snapshots[realm]
        return realm, buffer[int(rng.integers(len(buffer)))]

    def restore(self, env, realm, payload):
        from time import perf_counter

        started = perf_counter()
        restore_entry(env, payload)
        self.begin(env.session.game.level_num)
        self.visits[realm] = False
        self.restore_seconds = perf_counter() - started


class CurriculumStats:
    """Trainer-side realm scores and sampling weights.

    A realm's score is ``0.5 * fail + 0.5 * error``: ``fail`` is an EMA over every decided visit to
    the realm (normal or practice episodes: 1 if the agent did not clear it), and ``error`` is an
    EMA of the mean absolute GAE advantage of practice transitions that started there, relative to
    the largest such value. Sampling follows prioritized level replay: rank-based
    ``P_S ??(1 / rank) ** (1 / temperature)`` mixed with a staleness term ``P_C ??practice episodes
    since the realm was last practiced`` as ``(1 - staleness) * P_S + staleness * P_C``. Only realms
    with at least one saved snapshot are eligible.
    """

    def __init__(self, temperature=1.0, staleness=0.3, ema=0.1):
        if temperature <= 0:
            raise ValueError("curriculum temperature must be positive")
        if not 0 <= staleness <= 1:
            raise ValueError("curriculum staleness must be between 0 and 1")
        self.temperature, self.staleness, self.ema = temperature, staleness, ema
        self.fail, self.error = {}, {}
        self.snapshots = Counter()
        self.last_practiced = {}
        self.practice_total = 0
        self.attempts, self.passes = Counter(), Counter()  # cumulative, per realm
        self.reset_window()

    def reset_window(self):
        self.window_practice = Counter()  # practice episodes started per realm
        self.window_attempts, self.window_passes = Counter(), Counter()
        self.window_practice_realms = []
        self.window_captures = []
        self.window_restores = []

    def capture(self, realm, size, seconds):
        self.snapshots[realm] += 1
        self.window_captures.append((size, seconds))

    def episode(self, result):
        for realm, cleared in result.get("curriculum_visits", {}).items():
            realm = int(realm)
            previous = self.fail.get(realm)
            value = 0.0 if cleared else 1.0
            self.fail[realm] = value if previous is None else previous + self.ema * (value - previous)
            self.attempts[realm] += 1
            self.passes[realm] += bool(cleared)
            self.window_attempts[realm] += 1
            self.window_passes[realm] += bool(cleared)
        if result.get("curriculum_practice"):
            start = int(result["curriculum_realm"])
            self.practice_total += 1
            self.last_practiced[start] = self.practice_total
            self.window_practice[start] += 1
            self.window_practice_realms.append(int(result["realm"]))
        if "curriculum_restore_seconds" in result:
            self.window_restores.append(result["curriculum_restore_seconds"])

    def add_errors(self, errors):
        """errors: {realm: (sum of |advantage|, transitions)} from one learner update."""
        for realm, (total, count) in errors.items():
            if count:
                mean = total / count
                previous = self.error.get(int(realm))
                self.error[int(realm)] = mean if previous is None else previous + self.ema * (mean - previous)

    def eligible(self):
        return sorted(realm for realm, count in self.snapshots.items() if count > 0)

    def scores(self):
        realms = self.eligible()
        largest = max((self.error.get(realm, 0.0) for realm in realms), default=0.0)
        scores = {}
        for realm in realms:
            fail = self.fail.get(realm, 0.5)
            error = self.error.get(realm, 0.0) / largest if largest > 0 else 0.5
            scores[realm] = 0.5 * fail + 0.5 * error
        return scores

    def weights(self):
        """Sampling weights indexed by realm (zero for realms with no snapshot)."""
        result = np.zeros(LAST_REALM + 1)
        scores = self.scores()
        realms = list(scores)
        if not realms:
            return result
        # Rank 1 is the highest score. Ties keep the older realm first, deterministically.
        order = sorted(realms, key=lambda realm: (-scores[realm], realm))
        by_score = np.zeros(len(realms))
        for rank, realm in enumerate(order, 1):
            by_score[realms.index(realm)] = (1.0 / rank) ** (1.0 / self.temperature)
        by_score /= by_score.sum()
        stale = np.array([self.practice_total - self.last_practiced.get(realm, 0) for realm in realms], dtype=float)
        by_staleness = stale / stale.sum() if stale.sum() > 0 else np.full(len(realms), 1 / len(realms))
        mixed = (1 - self.staleness) * by_score + self.staleness * by_staleness
        for realm, weight in zip(realms, mixed):
            result[realm] = weight
        return result

    def summary(self):
        weights = self.weights()
        started = sum(self.window_practice.values())
        restores = self.window_restores
        captures = self.window_captures
        by_realm = {}
        for realm in sorted(set(self.snapshots) | set(self.window_attempts) | set(self.window_practice)):
            attempts = self.window_attempts[realm]
            by_realm[str(realm)] = {
                "practice_episodes": self.window_practice[realm],
                "attempts": attempts,
                "pass_rate": round(self.window_passes[realm] / attempts, 4) if attempts else None,
                "fail_ema": round(self.fail[realm], 4) if realm in self.fail else None,
                "advantage_error": round(self.error[realm], 4) if realm in self.error else None,
                "priority": round(float(weights[realm]), 4) if realm < len(weights) else None,
                "snapshots_captured": self.snapshots[realm]}
        return {
            "curriculum_practice_episodes": started,
            "curriculum_practice_mean_end_realm": (round(float(np.mean(self.window_practice_realms)), 2)
                                                   if self.window_practice_realms else None),
            "curriculum_snapshot_captures": len(captures),
            "curriculum_snapshot_mean_bytes": round(float(np.mean([size for size, _ in captures]))) if captures else None,
            "curriculum_snapshot_mean_capture_ms": (round(float(np.mean([s for _, s in captures])) * 1000, 2)
                                                    if captures else None),
            "curriculum_snapshot_mean_restore_ms": round(float(np.mean(restores)) * 1000, 2) if restores else None,
            "curriculum_by_realm": by_realm}
