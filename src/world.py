"""Synthetic request-count series for many zones, with labelled anomalies.

Each zone's log request rate per 5-minute bucket is

  level + growth * t + daily(slot) + weekly(day) + noise,

where noise is Student-t (6 degrees of freedom: heavy tails) passed through
an AR(1) filter. Anomalies are injected as events of 3-36 buckets:
spikes (x3-x20, e.g. an attack or a bot), drops (/3-/50, e.g. an outage)
and level shifts (+-1.0 in log, x2.7), on about 0.4% of buckets.

Worlds:
- iid: no autocorrelation, no growth, fixed seasonality. Conformal
  p-values are exchangeable here, so BH's FDR guarantee applies.
- realistic: AR(1) phi = 0.6, growth, seasonality that drifts slowly. Used
  for tuning.
- held_out: phi = 0.85, plus abrupt regime changes (a zone's daily pattern
  changes shape, or its level steps), which are *not* labelled anomalies.
"""
from dataclasses import dataclass

import numpy as np

SLOTS = 288  # 5-minute buckets per day


@dataclass
class World:
    zones: int = 200
    days: int = 42
    phi: float = 0.6
    noise_scale: float = 0.12
    growth: float = 0.3  # log growth over the whole period, max
    season_drift: float = 0.02
    regime_changes: float = 0.0  # per zone over the period
    anomaly_rate: float = 0.003
    level: tuple = (3.0, 9.0)  # log requests per bucket, per zone: uniform in this range
    weekly: float = 0.1  # sd of the day-of-week effect in log rate


IID = World(phi=0.0, growth=0.0, season_drift=0.0)
REALISTIC = World()
HELD_OUT = World(phi=0.85, regime_changes=1.5, season_drift=0.04)


def generate(w: World, seed: int):
    """Returns (counts float (zones, T), event id int (zones, T); 0 = normal,
    k > 0 = the k-th injected anomaly)."""
    rng = np.random.default_rng(seed)
    T = w.days * SLOTS
    Z = w.zones
    t = np.arange(T)
    slot, day = t % SLOTS, t // SLOTS
    level = rng.uniform(*w.level, Z)[:, None]
    growth = rng.uniform(-w.growth, w.growth, Z)[:, None] * t[None, :] / T
    # Daily shape: a few harmonics, drifting slowly via a random walk on amplitudes.
    daily = np.zeros((Z, T))
    for h in (1, 2, 3):
        a = rng.normal(0, 0.5 / h, (Z, 1)) + np.cumsum(rng.normal(0, w.season_drift / h, (Z, w.days)), 1)[:, day]
        ph = rng.uniform(0, 2 * np.pi, (Z, 1))
        daily += a * np.sin(2 * np.pi * h * slot[None, :] / SLOTS + ph)
    weekly = rng.normal(0, 1, (Z, 7))[:, day % 7] * w.weekly
    eps = rng.standard_t(6, (Z, T)) * w.noise_scale
    noise = np.zeros((Z, T))
    for i in range(T):
        noise[:, i] = (w.phi * noise[:, i - 1] if i else 0) + np.sqrt(1 - w.phi**2) * eps[:, i]
    log_rate = level + growth + daily + weekly + noise
    # Unlabelled regime changes.
    for z in range(Z):
        for _ in range(rng.poisson(w.regime_changes)):
            start = int(rng.integers(7 * SLOTS, T))
            if rng.random() < 0.5:
                log_rate[z, start:] += rng.choice([-1, 1]) * rng.uniform(0.2, 0.5)
            else:
                ph = rng.uniform(0, 2 * np.pi)
                log_rate[z, start:] += rng.uniform(0.2, 0.5) * np.sin(2 * np.pi * slot[start:] / SLOTS + ph)
    # Labelled anomalies, never in the first week (calibration warm-up).
    events = np.zeros((Z, T), dtype=np.int32)
    n_events = rng.poisson(w.anomaly_rate * Z * T / 15)
    for e in range(1, n_events + 1):
        z = int(rng.integers(Z))
        start = int(rng.integers(7 * SLOTS, T - 40))
        length = int(rng.integers(3, 37))
        kind = rng.integers(3)
        if kind == 0:
            delta = np.log(rng.uniform(3, 20))
        elif kind == 1:
            delta = -np.log(rng.uniform(3, 50))
        else:
            delta = rng.choice([-1, 1]) * 1.0
        log_rate[z, start:start + length] += delta
        events[z, start:start + length] = e  # overlaps keep the later id
    counts = rng.poisson(np.exp(log_rate)).astype(float)
    return counts, events
