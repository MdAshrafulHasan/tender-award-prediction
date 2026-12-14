"""Predict the awarded value (EUR) of public construction tenders.

Public function: train_and_predict(tenders_path, awards_path, test_path).
Run `python solution.py data results` to regenerate quality_report.json,
validation_metrics.json and predictions.csv from the data/ folder.
"""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
VAL_FRACTION = 0.20

NUMERIC_COLS = ["log_turnover", "log_duration", "log_employees", "company_age",
                "number_of_lots", "n_iso", "lead_time_days", "lead_time_missing",
                "pub_month", "turnover_per_employee_log", "nuts_missing"]
CATEGORY_COLS = ["cpv_group", "state", "procedure_type", "hq_region"]


# ---------------------------------------------------------------- features
def engineer(df):
    """Row-by-row feature building. Learns nothing from other rows, so no leakage."""
    out = pd.DataFrame(index=df.index)
    out["log_turnover"] = np.log1p(df["minimum_annual_turnover_eur"])
    out["log_duration"] = np.log1p(df["planned_contract_duration_days"])
    out["log_employees"] = np.log1p(df["minimum_employees"])
    out["company_age"] = df["minimum_company_age_years"]
    out["number_of_lots"] = df["number_of_lots"]

    iso_cols = ["requires_iso_9001", "requires_iso_14001", "requires_iso_45001",
                "requires_iso_50001", "requires_iso_27001"]
    out["n_iso"] = df[iso_cols].sum(axis=1)

    pub = pd.to_datetime(df["publication_date"])
    deadline = pd.to_datetime(df["tender_deadline"])
    out["lead_time_days"] = (deadline - pub).dt.days
    out["lead_time_missing"] = out["lead_time_days"].isna().astype(int)
    out["pub_month"] = pub.dt.month
    out["turnover_per_employee_log"] = out["log_turnover"] - out["log_employees"]
    out["nuts_missing"] = df["nuts_code"].isna().astype(int)

    out["cpv_group"] = df["cpv_code"].astype(str).str.zfill(8).str[:3]
    out["state"] = df["nuts_code"].fillna("MISSING").astype(str).str[:3]
    out["procedure_type"] = df["procedure_type"].fillna("MISSING")
    out["hq_region"] = df["company_headquarters_region"].fillna("MISSING")
    return out


# ---------------------------------------------------------------- metrics
def rmsle(actual, predicted):
    return float(np.sqrt(np.mean((np.log1p(actual) - np.log1p(predicted)) ** 2)))


def mae(actual, predicted):
    return float(np.mean(np.abs(actual - predicted)))


# ---------------------------------------------------------------- models
def make_models():
    """Fresh, unfitted models. All learned preprocessing lives inside the pipelines,
    so it is learned only from the data passed to .fit()."""
    prep_scaled = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORY_COLS),
    ])
    prep_trees = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORY_COLS),
    ])
    return {
        "ridge": Pipeline([("prep", prep_scaled), ("model", Ridge(alpha=10.0))]),
        "random_forest": Pipeline([("prep", prep_trees), ("model", RandomForestRegressor(
            n_estimators=300, min_samples_leaf=3, max_features=0.5,
            n_jobs=-1, random_state=SEED))]),
        "gradient_boosting": Pipeline([("prep", prep_trees), ("model", HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=400, max_leaf_nodes=15, min_samples_leaf=30,
            l2_regularization=1.0, random_state=SEED))]),
    }


def fit_predict_euros(model, X_fit, y_fit, X_new):
    """Train on log(1 + value), return predictions in euros (never negative)."""
    model.fit(X_fit, np.log1p(y_fit))
    return np.clip(np.expm1(model.predict(X_new)), 0, None)


# ---------------------------------------------------------------- data + split
def load_train(tenders_path, awards_path):
    tenders = pd.read_csv(tenders_path)
    awards = pd.read_csv(awards_path)
    df = tenders.merge(awards, on="record_id", validate="one_to_one")
    df["publication_date"] = pd.to_datetime(df["publication_date"])
    return df


def chronological_grouped_split(df):
    """Newest 20% of procedures (by earliest publication date) -> validation.
    Whole procedures go to one side only."""
    first_date = df.groupby("procedure_group_id")["publication_date"].min().sort_values(kind="stable")
    n_val = round(len(first_date) * VAL_FRACTION)
    val_procedures = set(first_date.index[-n_val:])
    is_val = df["procedure_group_id"].isin(val_procedures)
    return df[~is_val], df[is_val]


def validate(df):
    """Compare baseline and models on identical validation rows; pick the best by RMSLE."""
    fit, val = chronological_grouped_split(df)
    X_fit, X_val = engineer(fit), engineer(val)
    y_fit, y_val = fit["awarded_value"].to_numpy(), val["awarded_value"].to_numpy()

    results = {}
    baseline = np.full(len(y_val), np.median(y_fit))
    results["median_baseline"] = {"rmsle": rmsle(y_val, baseline), "mae": mae(y_val, baseline)}
    for name, model in make_models().items():
        pred = fit_predict_euros(model, X_fit, y_fit, X_val)
        results[name] = {"rmsle": rmsle(y_val, pred), "mae": mae(y_val, pred)}

    selected = min((k for k in results if k != "median_baseline"),
                   key=lambda k: results[k]["rmsle"])
    return {
        "validation": {
            "strategy": "chronological_grouped",
            "fit_rows": int(len(fit)),
            "validation_rows": int(len(val)),
            "procedure_group_overlap_rows":
                len(set(fit["procedure_group_id"]) & set(val["procedure_group_id"])),
        },
        "models": results,
        "selected_model": selected,
    }


# ---------------------------------------------------------------- train + predict
def train_and_predict(tenders_path, awards_path, test_path):
    """Return a DataFrame with columns record_id, predicted_value for every test row."""
    train = load_train(tenders_path, awards_path)
    test = pd.read_csv(test_path)

    selected = validate(train)["selected_model"]          # chosen on validation only
    model = make_models()[selected]
    pred = fit_predict_euros(model, engineer(train),       # refit on ALL labeled rows
                             train["awarded_value"].to_numpy(), engineer(test))
    return pd.DataFrame({"record_id": test["record_id"], "predicted_value": pred})


# ---------------------------------------------------------------- quality report
def quality_report(tenders_path, awards_path, test_path):
    tenders = pd.read_csv(tenders_path)
    awards = pd.read_csv(awards_path)
    test = pd.read_csv(test_path)

    def missingness(frame):
        return {c: {"count": int(frame[c].isna().sum()),
                    "rate": int(frame[c].isna().sum()) / len(frame)} for c in frame.columns}

    y = awards["awarded_value"]
    return {
        "files": {
            "tenders_train": {"rows": int(len(tenders)),
                              "duplicate_record_id": int(tenders["record_id"].duplicated().sum()),
                              "missingness": missingness(tenders)},
            "awards_train": {"rows": int(len(awards)),
                             "duplicate_record_id": int(awards["record_id"].duplicated().sum()),
                             "record_id_set_matches_tenders_train":
                                 set(awards["record_id"]) == set(tenders["record_id"])},
            "tenders_test": {"rows": int(len(test)),
                             "duplicate_record_id": int(test["record_id"].duplicated().sum()),
                             "missingness": missingness(test)},
        },
        "target_train": {
            "min": float(y.min()), "median": float(y.median()), "mean": float(y.mean()),
            "p90": float(y.quantile(0.90, interpolation="linear")),
            "p95": float(y.quantile(0.95, interpolation="linear")),
            "p99": float(y.quantile(0.99, interpolation="linear")),
            "max": float(y.max()),
        },
        "linkage": {
            "train_test_record_id_overlap": len(set(tenders["record_id"]) & set(test["record_id"])),
            "train_test_procedure_group_overlap":
                len(set(tenders["procedure_group_id"]) & set(test["procedure_group_id"])),
        },
    }


# ---------------------------------------------------------------- regenerate all outputs
if __name__ == "__main__":
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "."
    paths = (f"{data_dir}/tenders_train.csv", f"{data_dir}/awards_train.csv",
             f"{data_dir}/tenders_test.csv")

    with open(f"{out_dir}/quality_report.json", "w", encoding="utf-8") as f:
        json.dump(quality_report(*paths), f, indent=2)

    metrics = validate(load_train(paths[0], paths[1]))
    with open(f"{out_dir}/validation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    predictions = train_and_predict(*paths)
    predictions.to_csv(f"{out_dir}/predictions.csv", index=False)
    print("selected model:", metrics["selected_model"])
    print("saved quality_report.json, validation_metrics.json, predictions.csv")