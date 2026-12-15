"""FDR-controlled anomaly alerts on many traffic series.

    python experiment.py     # writes metrics.json; ~1 h on an M4 (2 processes)

Each hour, every zone's 12 new buckets get a p-value; Benjamini-Hochberg at
alpha = 0.1 runs over all 200 zones x 12 buckets. The weighted variant's
decay rho was chosen on one tuning seed of the realistic world (seed 100);
all reported runs use seeds 0-2. Every number in the README comes from
metrics.json.
"""
import json
import pathlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.alerts import detect, fdr_power, residuals
from src.world import HELD_OUT, IID, REALISTIC, generate

ROOT = pathlib.Path(__file__).resolve().parent
ALPHA = 0.1
WORLDS = {"iid": IID, "realistic": REALISTIC, "held_out": HELD_OUT}
SEEDS = (0, 1, 2)
RHOS = (0.999, 0.9995, 0.9998)
# (label, method, exclude, per_test)
DETECTORS = [
    ("Gaussian z, no correction", "gaussian", "labels_delayed", True),
    ("Gaussian z + BH", "gaussian", "labels_delayed", False),
    ("Robust (MAD) z + BH", "robust", "labels_delayed", False),
    ("Per-zone conformal + BH", "conformal", "labels_delayed", False),
    ("Pooled conformal + BH, contaminated calibration", "pooled", "none", False),
    ("Pooled conformal + BH, drop own alerts", "pooled", "alerts", False),
    ("Pooled conformal + BH, drop day-old incidents", "pooled", "labels_delayed", False),
    ("Weighted pooled conformal + BH, drop day-old incidents", "pooled_weighted", "labels_delayed", False),
    ("Pooled conformal + BH, oracle-clean calibration", "pooled", "labels", False),
]


def run(job):
    world, seed, label, method, exclude, per_test, rho = job
    counts, events = generate(WORLDS[world], seed)
    r = residuals(counts)
    alerts, _ = detect(r, method, ALPHA, events, rho=rho, exclude=exclude, per_test=per_test)
    return {"world": world, "seed": seed, "detector": label, "rho": rho, **fdr_power(alerts, events)}


def main():
    with ProcessPoolExecutor(2) as ex:
        tune = list(ex.map(run, [("realistic", 100, "tune", "pooled_weighted", "labels_delayed", False, r)
                                 for r in RHOS]))
        ok = [t for t in tune if t["fdr"] <= ALPHA] or tune
        rho = max(ok, key=lambda t: t["event_recall"])["rho"]
        print("tuning", tune, "chosen rho", rho, flush=True)
        jobs = [(w, s, lab, m, e, p, rho) for w in WORLDS for s in SEEDS for lab, m, e, p in DETECTORS]
        rows = list(ex.map(run, jobs))
    summary = {}
    for w in WORLDS:
        summary[w] = {}
        for lab, *_ in DETECTORS:
            rs = [r for r in rows if r["world"] == w and r["detector"] == lab]
            s = {k: float(np.mean([r[k] for r in rs])) for k in ("fdr", "bucket_power", "event_recall")}
            s["fdr_max_seed"] = float(max(r["fdr"] for r in rs))
            s["alerts_per_day"] = float(np.mean([r["alerts"] for r in rs]) / (WORLDS[w].days - 8))
            d = [r["median_delay_buckets"] for r in rs if r["median_delay_buckets"] is not None]
            s["median_delay_buckets"] = float(np.median(d)) if d else None
            summary[w][lab] = s
            print(w, lab, s, flush=True)
    out = {"setup": {"alpha": ALPHA, "zones": IID.zones, "days": IID.days, "bucket_minutes": 5,
                     "tests_per_batch": IID.zones * 12, "seeds": SEEDS, "rho_tuning": tune, "rho": rho},
           "summary": summary, "runs": rows}
    (ROOT / "metrics.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
