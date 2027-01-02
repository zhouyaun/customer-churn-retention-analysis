# Customer Churn Prediction & Retention Analysis

**Which customers are most likely to churn, how well can we rank them,
and what would we do with the ranking?**

[中文说明](README.zh-CN.md) · [Data dictionary](DATA_DICTIONARY.md) ·
[Data source & licence](data/README.md)

> Personal learning project by Zhou Yuan (applied statistics student).
> Code and documentation were organised with AI assistance; all numbers
> below come from running `src/analysis.py` and were reviewed by the
> author. Associations in this public sample are not causal effects.

## Key findings (held-out test set, n = 1,409)

| Model | ROC-AUC | 95% CI (bootstrap) | PR-AUC | 95% CI | Brier | ECE |
|---|---|---|---|---|---|---|
| Logistic regression (class-weighted) | **0.840** | 0.819–0.861 | **0.656** | 0.608–0.707 | 0.168 | 0.153 |
| Random forest (class-weighted) | 0.833 | 0.812–0.856 | 0.635 | 0.587–0.688 | **0.158** | **0.119** |
| Prevalence baseline | 0.500 | — | 0.265 | — | — | — |

- The two models' CIs overlap substantially: **the data do not establish
  that logistic regression is better than the random forest.** Logistic
  regression is preferred here only for interpretability.
- Highest-risk segments (observed churn): month-to-month contract
  **42.7%** vs two-year contract **2.8%**; tenure 0–6 months **52.9%**;
  fibre-optic **41.9%** vs DSL 19.0%. These are associations — contract
  choice is self-selected, and fibre-optic is confounded with price.
- Class weighting lifts recall (0.82 at threshold 0.5 for logistic
  regression) but **inflates predicted probabilities** (ECE 0.15):
  scores rank customers well but must be recalibrated before use as
  probabilities or expected-value inputs.

![Segment churn rates](outputs/fig1_segment_churn_rates.svg)
![ROC and PR curves](outputs/fig2_roc_pr_curves.svg)

## Data

- IBM Telco Customer Churn public sample: 7,043 customers × 21 columns,
  churn rate 26.54% (1,869 churned). Raw CSV is **not redistributed**;
  `python src/download_data.py` fetches it and verifies SHA-256
  (see `data/README.md` for provenance and licence notes).
- Cleaning: `TotalCharges` has 11 blank strings, all with `tenure = 0`
  (new customers, none churned). Rows are kept, value set to 0, and a
  `total_charges_was_blank` flag added so the choice is auditable.
- **Leakage control:** `customerID` (identifier) and raw `TotalCharges`
  (≈ tenure × monthly charges, near-collinear) are excluded. All
  preprocessing is inside an sklearn `Pipeline` fitted on training data
  only.

## Methods

- Stratified 60/20/20 train/validation/test split, seed 42
  (4,225 / 1,409 / 1,409; churn ≈ 26.5% in each).
- Features: demographics, tenure, services, contract, payment,
  `MonthlyCharges`, plus engineered `service_count`, `is_new_customer`
  (tenure ≤ 6), `has_internet`. One-hot encoding (`drop='first'`),
  median imputation + standardisation for numerics.
- Models: logistic regression (`class_weight='balanced'`, C = 1) vs
  random forest (500 trees, max depth 12, min leaf 5,
  `class_weight='balanced_subsample'`). Hyperparameters were fixed a
  priori, not tuned on the test set.
- **Thresholds are chosen on the validation set only** (best F1:
  0.615 logistic / 0.495 forest) and then applied to the test set;
  threshold 0.5 results are also reported. In production the threshold
  should come from retention cost vs customer value, not F1.
- Uncertainty: 1,000-resample percentile bootstrap CIs on the test set
  (models not refitted, so training variability is excluded) and
  expected calibration error (ECE) from 10 equal-width bins.
- 5-fold CV on the training set: ROC-AUC 0.845 ± 0.017 (logistic),
  0.846 ± 0.013 (forest) — consistent with test results, no obvious
  overfitting gap.

## Limitations

- **Snapshot, not a timeline:** no observation window or churn date, so
  this cannot support time-based validation or survival analysis;
  features like tenure are measured at snapshot time.
- **Not causal:** coefficients and impurity importances describe
  prediction, not intervention effects. "Move customers to two-year
  contracts" needs an experiment; loyal customers self-select into
  long contracts. Impurity importance is also biased toward
  high-cardinality/continuous features (tenure, charges).
- **Calibration:** class-weighted probabilities systematically overstate
  churn risk (see `outputs/calibration.csv`). Recalibrate (Platt /
  isotonic on validation data) before budgeting retention offers.
- **Generalisability:** a public sample from one telecom context;
  segment rates will not transfer directly to e-commerce or SaaS.
- No cost model: precision/recall trade-offs are shown, but the
  profit-optimal operating point depends on offer cost and margin,
  which the data do not contain.

## Reproduce

```bash
pip install -r requirements.txt   # Python >= 3.10, scikit-learn >= 1.3
python src/download_data.py       # fetch + checksum raw data
python src/analysis.py            # writes outputs/ (CSVs, SVGs, summary.json)
python -m unittest discover -s tests
```

Seed 42 throughout. Expected headline outputs: churn 26.54%, logistic
test ROC-AUC ≈ 0.840, PR-AUC ≈ 0.656.

## Repository layout

```
data/README.md          provenance, licence, checksum
DATA_DICTIONARY.md      variable definitions and feature engineering
src/download_data.py    fetch raw CSV with verification
src/analysis.py         cleaning, models, threshold/calibration, figures
outputs/                metrics, calibration, figures, summary.json,
                        cleaned_sample_200.csv (de-identified sample)
tests/test_smoke.py     checks headline numbers and CIs in summary.json
```

## Licence

Code and documentation: MIT (see `LICENSE`). Dataset: see
`data/README.md` (IBM sample data; not redistributed here).
