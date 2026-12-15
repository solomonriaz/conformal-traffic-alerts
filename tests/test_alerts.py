import numpy as np

from src.alerts import bh, detect, fdr_power, hour_pvalues, residuals
from src.world import IID, SLOTS, World, generate


def test_bh_matches_definition():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = rng.uniform(0, 1, 50) ** rng.uniform(1, 4)
        m = len(p)
        ps = np.sort(p)
        k = max([i + 1 for i in range(m) if ps[i] <= 0.1 * (i + 1) / m], default=0)
        rej = bh(p, 0.1)
        assert rej.sum() == k and (k == 0 or p[rej].max() <= ps[k - 1])


def test_bh_controls_fdr_on_independent_nulls():
    rng = np.random.default_rng(1)
    fdp = []
    for _ in range(2000):
        null = rng.uniform(0, 1, 90)
        alt = rng.uniform(0, 1e-3, 10)
        rej = bh(np.concatenate([null, alt]), 0.1)
        fdp.append(rej[:90].sum() / max(rej.sum(), 1))
    assert np.mean(fdp) <= 0.1 * 0.9 + 0.01  # BH controls at alpha * m0 / m


def test_conformal_pvalues_are_uniform_on_exchangeable_scores():
    """P(p <= a) <= a for split-conformal p-values when calibration and test are iid."""
    rng = np.random.default_rng(2)
    Z, window = 50, 2016
    excluded = np.zeros((Z, window + 12), dtype=bool)
    ps = []
    for method in ("conformal", "pooled"):
        p = []
        for k in range(40):
            r = rng.standard_t(6, (Z, window + 12)) * rng.uniform(0.5, 2, (Z, 1))
            p.append(hour_pvalues(r, np.abs(r), window, method, window, np.ones(window), excluded).ravel())
        p = np.concatenate(p)
        for a in (0.01, 0.05, 0.1, 0.5):
            assert np.mean(p <= a) <= a + 3 * np.sqrt(a / len(p)) + 1e-3
        ps.append(p)
    assert ps[1].min() < 1 / (window + 1)  # pooling reaches below one zone's resolution


def test_residuals_use_only_the_past():
    counts, _ = generate(World(zones=3, days=10), 0)
    r = residuals(counts)
    h = 9 * SLOTS
    changed = counts.copy()
    changed[:, h:] *= 50
    r2 = residuals(changed)
    assert np.allclose(r[:, :h], r2[:, :h], equal_nan=True) and not np.allclose(r[:, h:], r2[:, h:])


def test_fdr_metric_counts_false_alerts():
    events = np.zeros((2, 8 * SLOTS + 24), dtype=int)
    events[0, 8 * SLOTS:8 * SLOTS + 3] = 1
    alerts = np.zeros_like(events, dtype=bool)
    alerts[0, 8 * SLOTS] = True  # true
    alerts[1, 8 * SLOTS] = True  # false
    out = fdr_power(alerts, events)
    assert np.isclose(out["fdr"], (0.5 + 0.0) / 2) and out["event_recall"] == 1.0
    assert np.isclose(out["bucket_power"], 1 / 3)


def test_detect_runs_and_clean_calibration_is_not_worse():
    counts, events = generate(World(zones=20, days=12, phi=0.0, growth=0.0, season_drift=0.0), 3)
    r = residuals(counts)
    a_none, _ = detect(r, "pooled", 0.1, events, exclude="none")
    a_lab, _ = detect(r, "pooled", 0.1, events, exclude="labels")
    m = events > 0
    assert (a_lab & m).sum() >= (a_none & m).sum()


def test_global_null_false_alarm_rate_after_warm_up():
    """No anomalies, no autocorrelation: BH over pooled conformal p-values
    should raise any alert in at most ~alpha of hours (FWER = FDR here),
    including the days right after the one-week warm-up."""
    w = World(zones=60, days=16, phi=0.0, growth=0.0, season_drift=0.0, anomaly_rate=0.0)
    counts, events = generate(w, 5)
    a, _ = detect(residuals(counts), "pooled", 0.1, events, exclude="labels")
    hours = [a[:, h:h + 12].any() for h in range(8 * SLOTS, a.shape[1], 12)]
    assert np.mean(hours) <= 0.1 + 2 * np.sqrt(0.09 / len(hours))
