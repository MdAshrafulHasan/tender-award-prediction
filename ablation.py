import numpy as np

import solution
from solution import (chronological_grouped_split, engineer, fit_predict_euros,
                      load_train, make_models, rmsle)

df = load_train("data/tenders_train.csv", "data/awards_train.csv")
fit, val = chronological_grouped_split(df)
y_fit, y_val = fit["awarded_value"].to_numpy(), val["awarded_value"].to_numpy()
X_fit, X_val = engineer(fit), engineer(val)

# Fields that exist in real tender notices (no synthetic company requirements)
solution.NUMERIC_COLS[:] = ["lead_time_days", "lead_time_missing", "pub_month", "nuts_missing"]
solution.CATEGORY_COLS[:] = ["cpv_group", "state", "procedure_type"]

pred = fit_predict_euros(make_models()["random_forest"], X_fit, y_fit, X_val)
print("Random forest WITHOUT synthetic block  RMSLE:", round(rmsle(y_val, pred), 4))
print("For comparison, with all features: 0.4420, median baseline: 2.6086")