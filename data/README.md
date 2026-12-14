# Data

Place the following files here (not tracked in git):

| File | Contents |
|---|---|
| `tenders_train.csv` | pre-award tender features, labelled rows |
| `awards_train.csv` | `record_id,awarded_value` (EUR target) |
| `tenders_test.csv` | pre-award tender features for prediction, no labels |

Join `tenders_train.csv` and `awards_train.csv` one-to-one on `record_id`.
