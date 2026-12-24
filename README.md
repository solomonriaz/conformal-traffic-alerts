# Alerting on thousands of traffic series with a false-discovery guarantee

[![tests](https://github.com/solomonriaz/conformal-traffic-alerts/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/conformal-traffic-alerts/actions/workflows/tests.yml)

A CDN watches request rates for many zones, customers or POPs at once. Each one alerts when traffic looks anomalous. With 200 series checked every 5 minutes there are 2,400 tests an hour. A per-series threshold set at a 1-in-20 false-alarm rate floods the on-call: about 120 false alerts an hour.

The goal is a bound on the **false discovery rate (FDR)**: the share of alerts that are false. That needs valid p-values plus the [Benjamini-Hochberg](https://www.jstor.org/stable/2346101) (BH) procedure.

The question: which p-values actually give BH its guarantee on seasonal, autocorrelated, heavy-tailed traffic, and how much detection power is left?

**Result** (target FDR 10%, realistic world, 3 seeds):

- **Gaussian z-scores with BH: 45% of alerts are false**, on a held-out world 35%. Their p-values assume a normal tail, and the residuals are heavy-tailed.
- **Conformal p-values with BH stay under target**, but only with two changes:
  - pool the calibration set across series;
  - keep past anomalies out of it.
- **With realistic labels, conformal + BH alerts on 72% of anomaly events with 1.3% false alerts.** Here "realistic labels" means incidents confirmed a day later. On a held-out world with stronger autocorrelation and unlabelled regime changes, it alerts on 71% with 1.9% false.
- **With perfectly clean calibration** (an oracle), FDR is 9.0–9.6% across the three worlds, and recall 94–96% on the realistic and held-out worlds. That checks the guarantee at the target itself.
- **The obvious shortcut fails.** Removing the detector's *own* alerts from calibration is a feedback loop. Its FDR exceeds the 10% target: 15% on the realistic world, and up to 20% on a held-out seed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="Removing day-old incidents keeps conformal alerts under the 10% target. robust z-score 55.9%; Gaussian z-score 45.1%; conformal, own alerts removed 15.1%; conformal, day-old incidents removed 1.3%">
</picture>

## Method

**Traffic** ([`src/world.py`](src/world.py)). 200 zones, 42 days of 5-minute request counts (Poisson around a log-rate made of):

- a level between e³ and e⁹ requests per bucket;
- slow growth;
- a daily shape (3 harmonics) that drifts slowly;
- a day-of-week effect;
- Student-t noise (6 degrees of freedom) through an AR(1) filter.

**Anomalies.** Labelled events of 15 min–3 h on 0.4% of buckets (about 500 events per run):

- spikes ×3–×20;
- drops ÷3–÷50;
- level shifts ×2.7 or ÷2.7.

| world | AR(1) φ | other |
|---|---|---|
| iid | 0 | no growth, no seasonal drift; the residuals are close to exchangeable here |
| realistic | 0.6 | growth, seasonal drift; used for tuning |
| held out | 0.85 | 2× the seasonal drift, plus about 1.5 *unlabelled* regime changes per zone (a level step or a new daily shape) |

**Forecast and score** ([`src/alerts.py`](src/alerts.py)).

- **Forecast:** the median of the same 5-minute slot over the previous 7 days, plus a level correction (the median deviation over the last 6 hours). Everything is computed from strictly past data.
- **Score:** |actual − forecast|, in log counts.
- **Warm-up:** the first week has no forecast and never enters calibration.

**P-values for each new bucket.** Each hour, BH at α = 0.1 runs over all 200 × 12 new buckets.

- **Gaussian / robust z:** a normal tail with the s.d. (or 1.4826 × MAD) of the zone's past week of residuals.
- **Per-zone conformal:** (1 + #{past scores ≥ s}) / (n + 1) over the zone's past week (n = 2,016). Valid if past and new scores are exchangeable.
- **Pooled conformal:** each zone's scores are divided by that zone's median score, and all zones' past weeks form one calibration set of about 400,000 scores.
- **Weighted pooled:** past scores are weighted by ρ^age ([Barber et al., 2023](https://projecteuclid.org/journals/annals-of-statistics/volume-51/issue-2/Conformal-prediction-beyond-exchangeability/10.1214/23-AOS2276.full)). ρ was tuned on one seed of the realistic world, choosing from 0.999, 0.9995 and 0.9998.

**What leaves the calibration set:**

- *nothing*;
- *own alerts*: buckets this detector flagged;
- *day-old incidents*: true anomalies, once they are a day old, as if operators tag confirmed incidents the next day;
- *oracle*: every true anomaly, immediately.

**Metrics.**

- FDR: the mean over hourly batches of false alerts / max(alerts, 1).
- Event recall: the share of anomaly events with at least one alerted bucket.
- Bucket power: the share of anomalous buckets alerted.

All are averaged over seeds 0–2. Seed 100 is used only for tuning.

## Results

From `metrics.json`. Target FDR α = 10%.

| detector | realistic: FDR (worst seed) | realistic: event recall | realistic: bucket power | realistic: alerts/day | held out: FDR (worst seed) | held out: event recall |
|---|---|---|---|---|---|---|
| Gaussian z, p ≤ 0.1 per test (no BH) | 95.3% (95.6%) | 100% | 99.4% | 5,574 | 95.6% (95.7%) | 99.9% |
| Gaussian z + BH | 45.1% (47.5%) | 99.5% | 93.5% | 396 | 34.8% (35.6%) | 97.9% |
| Robust (MAD) z + BH | 55.9% (57.7%) | 100% | 96.3% | 512 | 46.5% (47.2%) | 99.7% |
| Per-zone conformal + BH | 1.0% (1.1%) | 37.9% | 14.7% | 43 | 2.8% (3.2%) | 40.6% |
| Pooled conformal + BH, nothing removed | 0.0% (0.0%) | 11.5% | 8.1% | 21 | 0.0% (0.1%) | 11.5% |
| Pooled conformal + BH, own alerts removed | **15.1% (16.8%)** | 88.8% | 80.2% | 256 | **11.3% (19.7%)** | 79.0% |
| **Pooled conformal + BH, day-old incidents removed** | **1.3% (1.5%)** | **72.2%** | 61.8% | 171 | **1.9% (2.1%)** | **70.7%** |
| Weighted pooled conformal + BH, day-old incidents removed | 1.0% (1.1%) | 67.2% | 57.2% | 157 | 1.5% (1.6%) | 66.1% |
| Pooled conformal + BH, oracle-clean calibration | 9.0% (9.3%) | 95.8% | 88.0% | 265 | 9.1% (9.7%) | 94.9% |

On the iid world, oracle-clean pooled conformal has an FDR of 9.6% (worst seed 9.8%).

**Why each line looks the way it does.**

- **Normal tails are wrong for this noise.**
  - BH needs p-values near 4 × 10⁻⁵ to fire. At that depth, a Student-t residual is far more often extreme than a normal one, so Gaussian p-values are far too small.
  - The robust (MAD) scale is smaller than the s.d. for heavy-tailed data, which makes it worse.
- **Per-zone conformal p-values cannot get small enough.** With a week of history, the smallest possible p-value is 1/2,017. BH over 2,400 tests needs about 4 × 10⁻⁵ for its first rejection, so it fires only in hours with many anomalies at once. Pooling scale-normalised scores across zones gives about 400,000 calibration scores, which fixes this.
- **Contamination kills power.**
  - Anomalies are 0.4% of buckets, far more than the 1-in-25,000 tail that BH needs. With past anomalies left in calibration, a new anomaly looks ordinary, and recall falls to 11.5%.
  - Removing them is what makes the method useful.
- **Removing your own alerts is a feedback loop.**
  - Every alert, true or false, leaves the calibration set. That thins the calibration tail, which makes the next alerts more likely.
  - FDR ends up above the target in every world: 12.7%, 15.1% and 11.3%, with a worst seed of 19.7%.
- **Day-old labels are the honest middle ground.**
  - Events from the past day are still in the calibration set, so p-values are conservative: 1.3–1.9% FDR against a 10% target.
  - Recall is 71–72% of events.
  - The gap to the oracle's 95–96% is the cost of the labelling delay.
- **Time-decay weighting did not help.** Tuning picked the weakest decay offered (ρ = 0.9998), and the unweighted version still has higher recall. On this data, recent drift is not what limits power: contamination is.
- **Every detector that alerts at all catches events in the first anomalous bucket.** The median delay is 0 in every row.

**Validity check** (in the tests): on simulated traffic with no anomalies, BH over pooled conformal p-values raises an alert in at most about α of hours, including the days right after the warm-up week.

A first version of this experiment let the warm-up week's placeholder residuals into the calibration set. That pushed the false-alarm rate to 71% on day 8. The test now guards against it.

## Run it

Python 3.12+ (SciPy 1.18).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                 # 7 tests, ~4 s
python experiment.py      # ~1 h on an M4 (2 processes); writes metrics.json
```

## Limitations

- **The traffic is simulated.** Real zones have holidays, deploys, outages of upstream networks, and correlated anomalies across zones, which BH's dependence assumptions handle only partly.
- **FDR is controlled per hourly batch, not over time.** Online FDR methods such as LORD and SAFFRON control it over the whole stream, at some cost in power.
- **"Day-old labels" assumes someone tags incidents.** With no labels at all, the honest options here are low power (nothing removed) or a broken guarantee (own alerts removed).
- **The bucket is the unit.** An operator cares about incidents, so a false alert at the edge of a true event counts as false here even if it is harmless.

## Data

No data are downloaded. All traffic is simulated from seeds.

## License

MIT
