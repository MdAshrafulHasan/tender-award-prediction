# Tender Award Value Prediction

Predicting the awarded contract value (EUR) of German public construction tenders from information
that is available **before** the award, using a leakage-safe scikit-learn pipeline.

**Result:** a random forest reaches a validation RMSLE of **0.44**, against **2.61** for a median
baseline. That is a typical error of about a factor of 1.56. Read the
[caveat on synthetic features](#important-caveat-synthetic-features) before interpreting this number.

## Why

Before publishing a tender, a procurement officer has to judge whether the planned budget is
realistic. Today that usually means searching old awards by hand. A model that estimates the likely
award value from the tender's characteristics gives a quick reference point. If the planned budget
falls outside half to double the estimate, the officer re-checks scope and cost basis. The estimate
supports the decision. It does not make it.

## Data

Each row is one EUR-denominated award linked to its pre-award tender lot, taken from EU Tenders
Electronic Daily (TED) notices for CPV division 45 (construction works) with German buyers.

| Split | Rows | Period |
|---|---|---|
| Training (with labels) | 10,775 | award publication year 2025 |
| Prediction set (no labels) | 5,000 | award publication year 2026 |

Features include publication date and tender deadline, CPV code, NUTS region, procedure type, number
of lots, and company requirements: minimum turnover, employees, company age, ISO certificates and
planned contract duration. The target is `awarded_value`. `record_id` is the join key, and
`procedure_group_id` is used only for grouped validation.

The dataset is **not included** in this repository. See [data/README.md](data/README.md) for the
expected file layout.

## Approach

**Data checks** ([results/quality_report.json](results/quality_report.json))
- No duplicate IDs. The training features and labels match one-to-one. No record or procedure is shared between training and prediction data.
- Missing values: NUTS region 19%, tender deadline 1–3%, everything else complete.
- The target is heavily skewed: median €246,580, mean €1.04M, maximum €712M. Models are trained on
  `log1p(awarded_value)`, and the evaluation metric is RMSLE.

**Features** (built row by row, so no information leaks between rows)
- Logs of turnover, contract duration and employees; company age; number of lots
- Number of required ISO certificates, log turnover per required employee
- Tender lead time in days (deadline − publication), with a missing-value flag; publication month
- CPV group (first three digits), German state (NUTS level 1), procedure type, headquarters region
- Imputation, scaling and one-hot encoding live inside scikit-learn pipelines, so they are learned only from the fitting data.
- Dropped: identifiers, `buyer_name` (about 1,400 unnormalised values), and `two_seater_company_cars` (no relationship with the target).

**Outliers:** none removed, because large contracts are real. Log-scale training limits their influence.

**Validation:** chronological and grouped by procedure. Procedures are ordered by their first
publication date, and the newest 20% go to validation, keeping all rows of a procedure on the same
side. That gives 8,679 fitting rows and 2,096 validation rows, with zero procedure overlap. This mimics
predicting future tenders.

## Results

| Model | RMSLE | MAE (EUR) |
|---|---|---|
| Median baseline | 2.6086 | 662,633 |
| Ridge (α = 10) | 1.0121 | 970,172 |
| **Random forest** (300 trees, min_samples_leaf = 3, max_features = 0.5) | **0.4420** | **135,721** |
| Gradient boosting (HistGB, lr = 0.05, 400 iterations, 15 leaves) | 0.4539 | 183,347 |

The model was chosen by validation RMSLE alone. The chosen model was then refitted on all 10,775
labelled rows to produce [results/predictions.csv](results/predictions.csv).

- **Accuracy:** 66% of validation predictions fall within 1.25× of the true value, 88% within 1.5×
  and 95% within 2×. About 1 in 30 is off by more than 3×.
- **Bias:** none overall (mean log error +0.007). The smallest 20% of contracts are overestimated by
  about 9%, and the largest 20% are underestimated by about 4%.
- **Outliers:** the 20 largest validation contracts cause 25% of the total euro error, so MAE says
  little about a typical contract.

## Important caveat: synthetic features

The company-requirement features in this dataset (minimum turnover, employees, company age, ISO
certificates, contract duration) are **synthetic: they were generated using the true award value**.
They are also the strongest predictors (log turnover correlates 0.90 with the log target).

To measure their effect, [ablation.py](ablation.py) retrains the random forest using only fields
found in real tender notices: CPV group, region, procedure type, lead time and publication month.

| Feature set | Validation RMSLE |
|---|---|
| All features | 0.4420 |
| Real notice fields only | 2.6369 |
| Median baseline | 2.6086 |

Without the synthetic block, the model is no better than the baseline. The 0.44 is therefore an upper
bound. This project shows a sound, leakage-free pipeline, not a model ready for real procurement use.

## Limitations and next steps

- German buyers and construction works only. Trained on 2025 data; the shift to 2026 is untested.
- No buyer estimate is available: TED contained no positive estimated contract values for this period.
- Next steps: add the contracting authority's own cost estimate and genuine requirements from
  procurement portals, and drop the synthetic features. Use the notice title and description
  (multilingual text features). Report prediction intervals instead of a single number.

## How to run

Requires Python 3.11.

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python solution.py data results   # writes quality_report.json, validation_metrics.json, predictions.csv
python ablation.py                # synthetic-feature ablation
```

The random seed is fixed (`SEED = 42`). A rerun in a fresh environment reproduced the predictions to
within 1e-6 EUR. The pipeline can also be used from Python:

```python
from solution import train_and_predict
preds = train_and_predict("data/tenders_train.csv", "data/awards_train.csv", "data/tenders_test.csv")
```

## Repository layout

```text
solution.py        data checks, features, validation, model selection, prediction
ablation.py        retrains without the synthetic feature block
requirements.txt   pinned dependencies (numpy, pandas, scikit-learn)
results/           quality_report.json, validation_metrics.json, predictions.csv
data/              place the CSV files here (not tracked)
```

Built with Python, pandas and scikit-learn. Claude (Anthropic) was used for explanations and code
review. All code was run and checked by me.
# tender-award-prediction
