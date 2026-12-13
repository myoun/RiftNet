"""Adaptive, popularity-weighted random spell bans (step 14).

A fixed ban list only moves the agent's favourites to the next ten or twelve spells. Here the trainer
tracks how often each spell is bought, and some episodes ban each spell with a probability that grows
with its current popularity. A banned spell is simply not purchasable in that episode (the env removes
it from the shop mask and shows it as unavailable, exactly like an unaffordable spell).
"""

from collections import Counter, deque
import math

import numpy as np


class BanController:
    """Popularity tracking, ban probabilities and the intensity ``k`` auto-tune. Trainer side only.

    ``rate[i]`` is an EMA, over the episodes in which spell i was purchasable, of "the agent bought it".
    Counting only purchasable episodes keeps a banned spell from looking unpopular (which would unban
    it next and oscillate). ``share = rate / sum(rate)``, and a spell is banned in a banned episode with
    probability ``min(pmax, k * share / max_share)``. ``k`` follows the top-10 share of purchases over
    the last ``window`` episodes toward ``target_top10``: too concentrated raises ``k``, diversified
    lowers it (multiplicative, clipped to ``[k_min, k_max]``).
    """

    def __init__(self, names, *, target_top10=0.6, k=0.5, pmax=0.9, ema=0.02, window=100, update_every=20,
                 gain=1.0, k_min=0.02, k_max=4.0):
        if not 0 < target_top10 <= 1:
            raise ValueError("ban target top-10 share must be in (0, 1]")
        if not 0 < pmax <= 1 or not 0 < ema <= 1:
            raise ValueError("pmax and ema must be in (0, 1]")
        if not k_min <= k <= k_max:
            raise ValueError(f"ban k must be between {k_min} and {k_max}")
        self.names = list(names)
        self.index = {name: i for i, name in enumerate(self.names)}
        self.rate = np.zeros(len(self.names))
        self.target, self.k, self.pmax, self.ema = target_top10, k, pmax, ema
        self.window, self.update_every, self.gain = window, update_every, gain
        self.k_min, self.k_max = k_min, k_max
        self.recent = deque(maxlen=window)  # Counter of spells bought, per episode (all episodes)
        self.episodes = 0

    def observe(self, bought, banned=()):
        """Record one finished episode: spells bought by the policy and spells that were banned."""
        bought = set(bought)
        banned = set(banned)
        mask = np.ones(len(self.names), dtype=bool)
        for name in banned:
            if name in self.index:
                mask[self.index[name]] = False
        hit = np.zeros(len(self.names))
        for name in bought:
            if name in self.index:
                hit[self.index[name]] = 1.0
        self.rate[mask] += self.ema * (hit[mask] - self.rate[mask])
        self.recent.append(Counter(bought))
        self.episodes += 1
        if self.episodes % self.update_every == 0:
            self.adapt()

    def diversity(self):
        counts = Counter()
        for episode in self.recent:
            counts.update(episode)
        return purchase_diversity(counts)

    def adapt(self):
        if len(self.recent) < self.window:
            return  # a partial window overstates how concentrated the purchases are
        top10 = self.diversity()["top10_share"]
        if top10 is None:
            return
        self.k = float(np.clip(self.k * math.exp(self.gain * (top10 - self.target)), self.k_min, self.k_max))

    def shares(self):
        total = self.rate.sum()
        return self.rate / total if total > 0 else np.zeros_like(self.rate)

    def probabilities(self):
        """Per catalog index ban probability (all zero until some purchases were seen)."""
        shares = self.shares()
        peak = shares.max() if shares.size else 0.0
        if peak <= 0:
            return np.zeros(len(self.names))
        return np.minimum(self.pmax, self.k * shares / peak)

    def top_banned(self, count=5):
        probabilities = self.probabilities()
        order = np.argsort(-probabilities)[:count]
        return {self.names[i]: round(float(probabilities[i]), 3) for i in order if probabilities[i] > 0}


def purchase_diversity(counts):
    """Distinct spells, top-10 share and entropy (nats) of a Counter of purchases."""
    total = sum(counts.values())
    if not total:
        return {"distinct": 0, "top10_share": None, "entropy": None}
    ordered = sorted(counts.values(), reverse=True)
    probabilities = [count / total for count in ordered]
    return {"distinct": len(counts), "top10_share": sum(ordered[:10]) / total,
            "entropy": -sum(p * math.log(p) for p in probabilities)}


def draw_bans(rng, probabilities):
    """Catalog indices banned in one episode: independent draws with the given probabilities."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    return np.flatnonzero(rng.random(len(probabilities)) < probabilities)
