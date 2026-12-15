"""Forecast residuals, p-values and Benjamini-Hochberg alerting.

Forecast: for each bucket, the median of log(1 + count) in the same
5-minute slot over the previous 7 days, plus the median of the last six
hours' deviations from those medians (a level correction; six hours so
that an anomaly, at most three hours long, cannot move the median). Residual =
actual - forecast; the nonconformity score is |residual|.

P-values for each new score, from the same zone's past scores (the
calibration window, the previous W buckets, recomputed every hour):
- gaussian: 2 * (1 - Phi(|r| / sd)) with sd of the window's residuals.
- robust: the same with sd = 1.4826 * MAD.
- conformal: (1 + #{s_i >= s}) / (n + 1) (split conformal; valid if the
  window and the new score are exchangeable).
- weighted: (1 + sum_i w_i 1[s_i >= s]) / (1 + sum_i w_i) with
  w_i = rho^age (non-exchangeable conformal, Barber et al., 2023): a
  guarantee that degrades gracefully under drift.
- pooled / pooled_weighted: the same, but each zone's scores are divided
  by that zone's median score and all zones' windows form one calibration
  set. A single zone's window has 2,016 scores, so its p-values cannot go
  below 1/2017, while BH over 2,400 tests an hour needs about 4e-5 for a
  first rejection: per-zone conformal p-values almost never alert.

Alerting: each hour, BH at level alpha over all zones x 12 buckets.

Past anomalies in the calibration window make new ones look ordinary (at
0.4% of buckets they outnumber the 1-in-25,000 tail BH needs), so
`detect` can drop past alerted buckets from the calibration set.
"""
import numpy as np
from scipy.stats import norm

from .world import SLOTS

HOUR = 12


def residuals(counts):
    y = np.log1p(counts)
    Z, T = y.shape
    lagged = np.stack([np.roll(y, d * SLOTS, axis=1) for d in range(1, 8)])
    base = np.median(lagged, axis=0)
    dev = y - base
    # Level correction from the previous six hours (strictly past data).
    L = 6 * HOUR
    win = np.lib.stride_tricks.sliding_window_view(np.pad(dev, ((0, 0), (L, 0)))[:, :-1], L, axis=1)
    corr = np.median(win, axis=2)
    r = y - base - corr
    r[:, : 7 * SLOTS + L] = np.nan  # no forecast in the first week: never used for calibration
    return r


def hour_pvalues(r, s, h, method, window, w, excluded):
    """P-values for the hour starting at bucket h. Calibration: each zone's
    previous `window` scores, minus any marked in `excluded`."""
    Z = r.shape[0]
    cal = s[:, h - window:h].copy()
    res = r[:, h - window:h].copy()
    ex = excluded[:, h - window:h]
    cal[ex] = np.nan
    res[ex] = np.nan
    test = s[:, h:h + HOUR]
    if method == "gaussian":
        return 2 * norm.sf(test / np.nanstd(res, 1, keepdims=True))
    if method == "robust":
        mad = np.nanmedian(np.abs(res - np.nanmedian(res, 1, keepdims=True)), 1, keepdims=True)
        return 2 * norm.sf(test / np.maximum(1.4826 * mad, 1e-3))
    if method in ("conformal", "weighted"):
        out = np.ones_like(test)
        for z in range(Z):
            ok = ~np.isnan(cal[z])
            c, wz = cal[z, ok], (w[ok] if method == "weighted" else np.ones(ok.sum()))
            order = np.argsort(c)
            tail = np.concatenate([np.cumsum(wz[order][::-1])[::-1], [0.0]])
            idx = np.searchsorted(c[order], test[z], side="left")
            out[z] = (1 + tail[idx]) / (1 + wz.sum())
        return out
    if method in ("pooled", "pooled_weighted"):
        # Scale each zone's scores by its own median score, then calibrate
        # against every zone's window at once.
        scale = np.maximum(np.nanmedian(cal, 1, keepdims=True), 1e-3)
        pc = (cal / scale).ravel()
        pw = np.tile(w, Z) if method == "pooled_weighted" else np.ones(Z * window)
        ok = ~np.isnan(pc)
        pc, pw = pc[ok], pw[ok]
        order = np.argsort(pc)
        tail = np.concatenate([np.cumsum(pw[order][::-1])[::-1], [0.0]])
        idx = np.searchsorted(pc[order], (test / scale).ravel(), side="left")
        return ((1 + tail[idx]) / (1 + pw.sum())).reshape(test.shape)
    raise ValueError(method)


def detect(r, method, alpha, events=None, window=2016, rho=0.999, exclude="none", per_test=False):
    """Hour by hour: p-values from the calibration window, then BH over all
    zones x 12 buckets (or a plain p <= alpha per test if per_test).

    exclude: which past buckets leave the calibration set:
      "none"   - every past score (anomalies contaminate the tail);
      "alerts" - buckets this detector alerted on (what an operator has);
      "labels" - true anomalies (an oracle; an upper bound on power);
      "labels_delayed" - true anomalies once a day old: incidents that
                 operators confirmed and tagged the next day.
    Returns (alerts, p)."""
    Z, T = r.shape
    s = np.abs(r)
    w = rho ** np.arange(window, 0, -1)
    alerts = np.zeros((Z, T), dtype=bool)
    p = np.ones((Z, T))
    excluded = (events > 0) if exclude == "labels" else np.zeros((Z, T), dtype=bool)
    for h in range(8 * SLOTS, T, HOUR):
        if exclude == "labels_delayed":
            excluded[:, h - SLOTS - HOUR:h - SLOTS] = events[:, h - SLOTS - HOUR:h - SLOTS] > 0
        ph = np.clip(hour_pvalues(r, s, h, method, window, w, excluded), 0, 1)
        p[:, h:h + HOUR] = ph
        a = ph <= alpha if per_test else bh(ph.ravel(), alpha).reshape(ph.shape)
        alerts[:, h:h + HOUR] = a
        if exclude == "alerts":
            excluded[:, h:h + HOUR] = a
    return alerts, p


def bh(p, alpha):
    """Benjamini-Hochberg: boolean rejections for a flat array of p-values."""
    m = len(p)
    order = np.argsort(p)
    ok = p[order] <= alpha * np.arange(1, m + 1) / m
    rej = np.zeros(m, dtype=bool)
    if ok.any():
        rej[order[: np.flatnonzero(ok)[-1] + 1]] = True
    return rej


def fdr_power(alerts, events, start=8 * SLOTS):
    """Empirical FDR (mean over hourly batches of false / max(alerts, 1)),
    bucket power (share of anomalous buckets alerted), event recall (share
    of anomaly events with at least one alerted bucket) and the median
    delay in buckets from an event's start to its first alert, after
    `start`."""
    Z, T = alerts.shape
    mask = events > 0
    fdps = []
    for h in range(start, T, HOUR):
        a, m = alerts[:, h:h + HOUR], mask[:, h:h + HOUR]
        fdps.append((a & ~m).sum() / max(a.sum(), 1))
    a, m, ev = alerts[:, start:], mask[:, start:], events[:, start:]
    ids = np.unique(ev[ev > 0])
    hit_ids = set(np.unique(ev[a & m]).tolist())
    delays = []
    for e in hit_ids:
        z, t = np.nonzero(ev == e)
        first = t.min()
        delays.append(int(np.flatnonzero(a[z[0], first:t.max() + 1])[0]))
    return {"fdr": float(np.mean(fdps)), "bucket_power": float((a & m).sum() / max(m.sum(), 1)),
            "event_recall": len(hit_ids) / max(len(ids), 1),
            "median_delay_buckets": float(np.median(delays)) if delays else None,
            "alerts": int(a.sum()), "events": int(len(ids))}
