"""
09_scott_xgboost.py
===================
XGBoost module for SCOTT.

OBJECTIVE
---------
Evaluate whether a non-linear gradient boosting model can improve
out-of-sample forecasting of:

    NEETRATE(i,t+1)

relative to the strong naive persistence benchmark:

    y_hat(i,t+1) = NEETRATE(i,t)

PROTOCOL
--------
- expanding-window walk-forward validation;
- target years: 2013-2023;
- no random train/test split for final evaluation;
- median imputation fitted on training folds only;
- compact hyperparameter search performed inside each fold using
  a time-respecting inner validation split;
- features that are entirely unavailable in a historical training fold
  are excluded from that fold rather than imputed from future information;
- three main feature sets:
    1. with_EIRI
    2. without_EIRI
    3. structural_only_without_current_NEET
- metrics:
    MAE
    RMSE
    R2

INTERPRETATION
--------------
The primary question is whether XGBoost beats the naive persistence
benchmark overall and across historical subperiods.

A second question is whether EIRI adds predictive information.

A third question is whether structural conditions can forecast future
NEETRATE even when current NEETRATE is excluded.

INPUT
-----
scott/data/SCOTT_DATASET.csv
scott/data/SCOTT_WALK_FORWARD_FOLDS.csv
scott/data/SCOTT_FEATURE_MANIFEST.csv

OUTPUT
------
scott/outputs/
scott/models/
"""

from temporal_features import transform_fold
from pathlib import Path
import sys
import json
import joblib
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    from xgboost import XGBRegressor
except ImportError:
    print(
        "ERRORE: xgboost non installato.\n"
        "Installa con:\n"
        "    py -m pip install xgboost"
    )
    sys.exit(1)


# ============================================================
# 0. CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
SCOTT_DIR = SCRIPT_DIR.parents[1] / "outputs" / "scott"
DATA_DIR = SCOTT_DIR / "data"
OUTPUT_DIR = SCOTT_DIR / "outputs"
MODEL_DIR = SCOTT_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DATA_FILE = DATA_DIR / "SCOTT_DATASET.csv"
FOLD_FILE = DATA_DIR / "SCOTT_WALK_FORWARD_FOLDS.csv"
MANIFEST_FILE = DATA_DIR / "SCOTT_FEATURE_MANIFEST.csv"

for f in [DATA_FILE, FOLD_FILE, MANIFEST_FILE]:
    if not f.exists():
        print(f"ERRORE: file non trovato: {f}")
        print("Esegui prima 07_scott_dataset.py.")
        sys.exit(1)

TARGET = "TARGET_NEETRATE_T1"
RANDOM_STATE = 42

EIRI_RELATED = {
    "EIRI_Z",
    "EIRI_LAG1",
    "EIRI_CHANGE_1Y",
}

CURRENT_NEET_RELATED = {
    "NEETRATE",
    "NEET_LAG1",
    "NEET_CHANGE_1Y",
}

# Eight deliberately modest candidate configurations.
# This is sufficient for a small panel and avoids an unnecessarily
# expensive hyperparameter search.
PARAM_COMBINATIONS = [
    {"n_estimators": 150, "max_depth": 2, "learning_rate": 0.05,
     "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 1},
    {"n_estimators": 250, "max_depth": 2, "learning_rate": 0.03,
     "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 1},
    {"n_estimators": 250, "max_depth": 2, "learning_rate": 0.05,
     "subsample": 1.0, "colsample_bytree": 0.8, "min_child_weight": 1},
    {"n_estimators": 300, "max_depth": 2, "learning_rate": 0.03,
     "subsample": 1.0, "colsample_bytree": 1.0, "min_child_weight": 3},
    {"n_estimators": 150, "max_depth": 3, "learning_rate": 0.05,
     "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 1},
    {"n_estimators": 250, "max_depth": 3, "learning_rate": 0.03,
     "subsample": 0.8, "colsample_bytree": 1.0, "min_child_weight": 1},
    {"n_estimators": 250, "max_depth": 3, "learning_rate": 0.05,
     "subsample": 1.0, "colsample_bytree": 0.8, "min_child_weight": 3},
    {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.03,
     "subsample": 1.0, "colsample_bytree": 1.0, "min_child_weight": 3},
]


# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
folds = pd.read_csv(FOLD_FILE)
manifest = pd.read_csv(MANIFEST_FILE)

df["YEAR"] = pd.to_numeric(df["YEAR"], errors="coerce")
df["TARGET_YEAR"] = pd.to_numeric(df["TARGET_YEAR"], errors="coerce")

feature_cols = manifest.loc[
    manifest["used_in_main_SCOTT"] == True,
    "feature"
].tolist()

feature_cols = [c for c in feature_cols if c in df.columns]

FEATURE_SETS = {
    "with_EIRI": feature_cols,
    "without_EIRI": [
        c for c in feature_cols
        if c not in EIRI_RELATED
    ],
    "structural_only_without_current_NEET": [
        c for c in feature_cols
        if c not in EIRI_RELATED
        and c not in CURRENT_NEET_RELATED
    ],
}

print("=" * 78)
print("SCOTT XGBOOST")
print("=" * 78)
print(f"Rows: {len(df)}")
print(f"Countries: {df['GEO'].nunique()}")

for name, cols in FEATURE_SETS.items():
    print(f"{name}: {len(cols)} features")


# ============================================================
# 2. HELPERS
# ============================================================

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def score_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def available_features(train_df, requested_features):
    """Use only variables with at least one observed value in the training fold."""
    return [c for c in requested_features if train_df[c].notna().any()]


def fold_safe_eiri_transform(train_df, test_df, features):
    return transform_fold(train_df, test_df)


def build_model(params):
    return XGBRegressor(
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=1,
        eval_metric="rmse",
        tree_method="hist",
        reg_alpha=0.0,
        reg_lambda=1.0,
        **params,
    )


def fit_with_imputation(
    train_df,
    features,
    params
):
    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(
        train_df[features]
    )

    y_train = train_df[TARGET].to_numpy()

    model = build_model(params)

    model.fit(
        X_train,
        y_train
    )

    return imputer, model


def inner_temporal_tuning(
    outer_train,
    features
):
    """
    Time-respecting tuning:
    last target year inside outer_train is held out as inner validation.
    """
    max_inner_year = int(
        outer_train["TARGET_YEAR"].max()
    )

    inner_valid_year = max_inner_year

    inner_train = outer_train.loc[
        outer_train["TARGET_YEAR"] < inner_valid_year
    ].copy()

    inner_valid = outer_train.loc[
        outer_train["TARGET_YEAR"] == inner_valid_year
    ].copy()

    # If too little history exists, use default first combination.
    if len(inner_train) < 80 or len(inner_valid) < 5:
        return PARAM_COMBINATIONS[0], np.nan

    # Availability must be assessed on inner training only.
    # A variable unavailable at that historical point cannot enter tuning.
    inner_train, inner_valid = transform_fold(inner_train, inner_valid)
    inner_features = available_features(inner_train, features)

    if not inner_features:
        raise RuntimeError("Nessuna feature disponibile nell'inner training fold.")


    best_params = None
    best_rmse = np.inf

    for params in PARAM_COMBINATIONS:
        imputer = SimpleImputer(strategy="median")

        X_train = imputer.fit_transform(
            inner_train[inner_features]
        )

        X_valid = imputer.transform(
            inner_valid[inner_features]
        )

        y_train = inner_train[TARGET]
        y_valid = inner_valid[TARGET]

        model = build_model(params)

        model.fit(
            X_train,
            y_train
        )

        pred = model.predict(X_valid)

        this_rmse = rmse(
            y_valid,
            pred
        )

        if this_rmse < best_rmse:
            best_rmse = this_rmse
            best_params = params

    return best_params, best_rmse


# ============================================================
# 3. WALK-FORWARD XGBOOST
# ============================================================

prediction_rows = []
metric_rows = []
tuning_rows = []
availability_rows = []

total_folds = len(folds)

for fold_number, (_, fold) in enumerate(folds.iterrows(), start=1):
    test_target_year = int(
        fold["test_target_year"]
    )

    train = df.loc[
        df["TARGET_YEAR"] < test_target_year
    ].copy()

    test = df.loc[
        df["TARGET_YEAR"] == test_target_year
    ].copy()

    if train.empty or test.empty:
        continue

    y_test = test[TARGET].to_numpy()

    print(
        f"\nFold {fold_number}/{total_folds} | target year {test_target_year} "
        f"| train N={len(train)} | test N={len(test)}"
    )

    for feature_set_name, requested_features in FEATURE_SETS.items():

        # Only information historically available in this outer training
        # window is allowed to enter the fitted model.
        train_model, test_model = transform_fold(train, test)
        features = available_features(train_model, requested_features)
        excluded = [c for c in requested_features if c not in features]

        print(
            f"  {feature_set_name}: {len(features)}/{len(requested_features)} "
            f"features available"
            + (f" | excluded: {', '.join(excluded)}" if excluded else "")
        )

        availability_rows.append({
            "test_target_year": test_target_year,
            "feature_set": feature_set_name,
            "n_requested": len(requested_features),
            "n_available": len(features),
            "available_features": "|".join(features),
            "excluded_all_missing_in_train": "|".join(excluded),
        })


        best_params, inner_rmse = inner_temporal_tuning(
            train,
            features
        )

        tuning_rows.append({
            "test_target_year": test_target_year,
            "feature_set": feature_set_name,
            "inner_validation_rmse": inner_rmse,
            "best_params_json": json.dumps(
                best_params,
                sort_keys=True
            ),
        })

        imputer, model = fit_with_imputation(
            train_model,
            features,
            best_params
        )

        X_test = imputer.transform(
            test_model[features]
        )

        pred = model.predict(X_test)

        scores = score_metrics(
            y_test,
            pred
        )

        metric_rows.append({
            "model": "XGBoost",
            "feature_set": feature_set_name,
            "test_target_year": test_target_year,
            "N_train": len(train),
            "N_test": len(test),
            **scores,
        })

        for idx, p in zip(test.index, pred):
            prediction_rows.append({
                "GEO": test.loc[idx, "GEO"],
                "YEAR": int(test.loc[idx, "YEAR"]),
                "TARGET_YEAR": int(
                    test.loc[idx, "TARGET_YEAR"]
                ),
                "observed": test.loc[idx, TARGET],
                "predicted": p,
                "model": "XGBoost",
                "feature_set": feature_set_name,
            })


# ============================================================
# 4. EXPORT RAW RESULTS
# ============================================================

predictions = pd.DataFrame(prediction_rows)
metrics = pd.DataFrame(metric_rows)
tuning = pd.DataFrame(tuning_rows)
availability = pd.DataFrame(availability_rows)

availability.to_csv(
    OUTPUT_DIR / "09_xgboost_feature_availability_by_fold.csv",
    index=False,
    encoding="utf-8-sig"
)

predictions["error"] = (
    predictions["predicted"]
    - predictions["observed"]
)

predictions["abs_error"] = (
    predictions["error"].abs()
)

predictions["sq_error"] = (
    predictions["error"] ** 2
)

predictions.to_csv(
    OUTPUT_DIR / "09_xgboost_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

metrics.to_csv(
    OUTPUT_DIR / "09_xgboost_metrics_by_year.csv",
    index=False
)

tuning.to_csv(
    OUTPUT_DIR / "09_xgboost_tuning_by_fold.csv",
    index=False
)


# ============================================================
# 5. AGGREGATE XGBOOST METRICS
# ============================================================

aggregate_rows = []

for feature_set, g in predictions.groupby(
    "feature_set"
):
    scores = score_metrics(
        g["observed"],
        g["predicted"]
    )

    aggregate_rows.append({
        "model": "XGBoost",
        "feature_set": feature_set,
        "N": len(g),
        "target_year_min": int(
            g["TARGET_YEAR"].min()
        ),
        "target_year_max": int(
            g["TARGET_YEAR"].max()
        ),
        **scores,
    })

aggregate = pd.DataFrame(
    aggregate_rows
).sort_values("RMSE")

aggregate.to_csv(
    OUTPUT_DIR / "09_xgboost_metrics_overall.csv",
    index=False
)


# ============================================================
# 6. LOAD BASELINES FOR DIRECT COMPARISON
# ============================================================

BASELINE_FILE = (
    OUTPUT_DIR
    / "08_baseline_metrics_overall.csv"
)

if BASELINE_FILE.exists():
    baselines = pd.read_csv(BASELINE_FILE)

    comparison = pd.concat(
        [
            baselines,
            aggregate
        ],
        ignore_index=True,
        sort=False
    ).sort_values("RMSE")

else:
    baselines = pd.DataFrame()
    comparison = aggregate.copy()

comparison.to_csv(
    OUTPUT_DIR / "09_all_model_comparison.csv",
    index=False
)


# ============================================================
# 7. XGBOOST EIRI ABLATION – COMMON TEST SAMPLE
# ============================================================

ablation_rows = []

with_pred = predictions.loc[
    predictions["feature_set"] == "with_EIRI",
    ["GEO", "YEAR", "TARGET_YEAR", "observed", "predicted"]
].rename(columns={"predicted": "predicted_with_EIRI"})

without_pred = predictions.loc[
    predictions["feature_set"] == "without_EIRI",
    ["GEO", "YEAR", "TARGET_YEAR", "observed", "predicted"]
].rename(columns={"predicted": "predicted_without_EIRI"})

common = with_pred.merge(
    without_pred,
    on=["GEO", "YEAR", "TARGET_YEAR"],
    how="inner",
    suffixes=("_with", "_without"),
    validate="one_to_one",
)

if not common.empty:
    if not np.allclose(
        common["observed_with"].to_numpy(),
        common["observed_without"].to_numpy(),
        equal_nan=True,
    ):
        raise RuntimeError(
            "EIRI ablation: observed targets differ across paired predictions."
        )

    common = common.loc[
        common["observed_with"].notna()
        & common["predicted_with_EIRI"].notna()
        & common["predicted_without_EIRI"].notna()
    ].copy()

    y_common = common["observed_with"].to_numpy()
    scores_with = score_metrics(
        y_common, common["predicted_with_EIRI"].to_numpy()
    )
    scores_without = score_metrics(
        y_common, common["predicted_without_EIRI"].to_numpy()
    )

    ablation_rows.append({
        "model": "XGBoost",
        "N_common_test": len(common),
        "target_year_min": int(common["TARGET_YEAR"].min()),
        "target_year_max": int(common["TARGET_YEAR"].max()),
        "RMSE_with_EIRI": scores_with["RMSE"],
        "RMSE_without_EIRI": scores_without["RMSE"],
        "RMSE_delta_with_minus_without":
            scores_with["RMSE"] - scores_without["RMSE"],
        "MAE_with_EIRI": scores_with["MAE"],
        "MAE_without_EIRI": scores_without["MAE"],
        "MAE_delta_with_minus_without":
            scores_with["MAE"] - scores_without["MAE"],
        "R2_with_EIRI": scores_with["R2"],
        "R2_without_EIRI": scores_without["R2"],
        "R2_delta_with_minus_without":
            scores_with["R2"] - scores_without["R2"],
    })

    common.to_csv(
        OUTPUT_DIR / "09_xgboost_eiri_ablation_common_sample_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

ablation = pd.DataFrame(ablation_rows)
ablation.to_csv(
    OUTPUT_DIR / "09_xgboost_eiri_ablation.csv",
    index=False
)


# ============================================================
# 8. PERFORMANCE BY HISTORICAL PERIOD
# ============================================================

def period_label(year):
    if year <= 2019:
        return "Pre-Covid"
    if year <= 2021:
        return "Covid / transition"
    return "Post-invasion"


predictions["PERIOD"] = (
    predictions["TARGET_YEAR"]
    .apply(period_label)
)

period_rows = []

for (
    feature_set,
    period
), g in predictions.groupby(
    ["feature_set", "PERIOD"]
):
    scores = score_metrics(
        g["observed"],
        g["predicted"]
    )

    period_rows.append({
        "model": "XGBoost",
        "feature_set": feature_set,
        "period": period,
        "N": len(g),
        **scores,
    })

period_metrics = pd.DataFrame(
    period_rows
)

period_metrics.to_csv(
    OUTPUT_DIR / "09_xgboost_metrics_by_period.csv",
    index=False
)


# ============================================================
# 9. PERFORMANCE BY COUNTRY
# ============================================================

country_rows = []

for (
    feature_set,
    geo
), g in predictions.groupby(
    ["feature_set", "GEO"]
):
    scores = score_metrics(
        g["observed"],
        g["predicted"]
    )

    country_rows.append({
        "model": "XGBoost",
        "feature_set": feature_set,
        "GEO": geo,
        "N": len(g),
        **scores,
    })

country_metrics = pd.DataFrame(
    country_rows
)

country_metrics.to_csv(
    OUTPUT_DIR / "09_xgboost_metrics_by_country.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 10. FIGURE: ALL MODEL RMSE COMPARISON
# ============================================================

plot = comparison.sort_values(
    "RMSE"
).copy()

plot["label"] = (
    plot["model"]
    + " | "
    + plot["feature_set"]
)

fig, ax = plt.subplots(
    figsize=(10, 6.5)
)

ax.barh(
    plot["label"],
    plot["RMSE"]
)

ax.set_xlabel("Out-of-sample RMSE")
ax.set_ylabel("")
ax.set_title("SCOTT model comparison")
ax.grid(axis="x", alpha=.2)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "09_all_model_rmse_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_DIR / "09_all_model_rmse_comparison.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 11. FIGURE: XGBOOST RMSE BY YEAR
# ============================================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

for feature_set, g in metrics.groupby(
    "feature_set"
):
    ax.plot(
        g["test_target_year"],
        g["RMSE"],
        marker="o",
        label=feature_set
    )

ax.axvline(
    2020,
    linestyle="--",
    linewidth=1
)

ax.axvline(
    2022,
    linestyle=":",
    linewidth=1
)

ax.set_xlabel("Target year")
ax.set_ylabel("RMSE")
ax.set_title("SCOTT XGBoost performance over time")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=.2)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "09_xgboost_rmse_by_year.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_DIR / "09_xgboost_rmse_by_year.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 12. FIGURE: BEST XGBOOST OBSERVED vs PREDICTED
# ============================================================

best_xgb = aggregate.iloc[0]
best_feature_set = best_xgb["feature_set"]

best_pred = predictions[
    predictions["feature_set"]
    == best_feature_set
].copy()

fig, ax = plt.subplots(
    figsize=(6.8, 6.2)
)

ax.scatter(
    best_pred["observed"],
    best_pred["predicted"],
    alpha=.55,
    s=24
)

lo = min(
    best_pred["observed"].min(),
    best_pred["predicted"].min()
)

hi = max(
    best_pred["observed"].max(),
    best_pred["predicted"].max()
)

ax.plot(
    [lo, hi],
    [lo, hi],
    linestyle="--",
    linewidth=1
)

ax.set_xlabel("Observed NEETRATE")
ax.set_ylabel("Predicted NEETRATE")
ax.set_title(
    f"Best XGBoost: {best_feature_set}"
)

ax.grid(alpha=.2)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "09_best_xgboost_observed_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_DIR / "09_best_xgboost_observed_vs_predicted.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 13. FINAL MODEL FOR SHAP / APP PROTOTYPE
# ============================================================

# We train the best XGBoost feature specification on all rows
# with target years < 2023. This is for the next module and app
# prototyping. The 2023 fold remains genuinely out-of-sample
# in the validation results above.

final_train = df.loc[
    df["TARGET_YEAR"] < 2023
].copy()

final_train, _ = transform_fold(final_train, final_train.iloc[:0])

best_features_requested = FEATURE_SETS[
    best_feature_set
]
best_features = available_features(
    final_train,
    best_features_requested
)

# We choose the modal/most frequent best parameter set
# across outer folds for the winning feature set.
winning_tuning = tuning.loc[
    (tuning["feature_set"] == best_feature_set) & (tuning["test_target_year"] < 2023)
].copy()

if len(winning_tuning):
    param_counts = (
        winning_tuning["best_params_json"]
        .value_counts()
    )

    final_params = json.loads(
        param_counts.index[0]
    )
else:
    final_params = PARAM_COMBINATIONS[0]

final_imputer, final_model = fit_with_imputation(
    final_train,
    best_features,
    final_params
)

joblib.dump(
    final_imputer,
    MODEL_DIR / "scott_xgboost_imputer.joblib"
)

joblib.dump(
    final_model,
    MODEL_DIR / "scott_xgboost_model.joblib"
)

(
    MODEL_DIR
    / "scott_xgboost_features.json"
).write_text(
    json.dumps(
        best_features,
        indent=2
    ),
    encoding="utf-8"
)

(
    MODEL_DIR
    / "scott_xgboost_params.json"
).write_text(
    json.dumps(
        final_params,
        indent=2,
        sort_keys=True
    ),
    encoding="utf-8"
)

(
    MODEL_DIR
    / "scott_xgboost_metadata.json"
).write_text(
    json.dumps(
        {
            "feature_set": best_feature_set,
            "training_target_year_max": 2022,
            "validation_target_year_max": 2023,
            "model_type": "XGBRegressor",
            "target": TARGET,
        },
        indent=2
    ),
    encoding="utf-8"
)


# ============================================================
# 14. README
# ============================================================

readme = """
SCOTT XGBOOST – METHODOLOGICAL NOTES
====================================

PRIMARY QUESTION
----------------
Does XGBoost improve one-year-ahead NEETRATE forecasting relative
to naive persistence?

FEATURE SETS
------------
1. with_EIRI
2. without_EIRI
3. structural_only_without_current_NEET

The third specification removes:
    NEETRATE
    NEET_LAG1
    NEET_CHANGE_1Y
    EIRI_Z
    EIRI_LAG1
    EIRI_CHANGE_1Y

Its purpose is not necessarily to maximize forecast accuracy.
It tests whether structural socioeconomic conditions alone contain
prospective information about next-year NEET vulnerability.

VALIDATION
----------
Expanding-window walk-forward validation.

No random split is used for final metrics.

HYPERPARAMETER TUNING
---------------------
Within each outer training fold, the latest available target year is
used as an inner temporal validation set.

Eight candidate configurations are evaluated because the panel is limited
in size. A massive hyperparameter search would add computational cost and
risk overfitting the validation procedure itself.

MISSING DATA
------------
Median imputation is fitted separately inside each training fold. Variables
that are entirely missing in a historical training window are excluded from
that fold and may enter later folds once observations become available.

EIRI ABLATION
-------------
The main XGBoost model is estimated both with and without EIRI-related
features.

For validation, all EIRI indicators and AROPE bridge parameters are fitted
within each training time window; lag and change are rebuilt consistently. The with/without EIRI comparison is evaluated on the exact same
paired country-year test sample.

INTERPRETATION
--------------
If XGBoost fails to beat persistence, the result must be reported.
SCOTT is not defined as "XGBoost at all costs".

The best validated predictive specification will be passed to:
    10_scott_explain.py

where SHAP-based global and local explanations will be produced.

NEXT
----
10_scott_explain.py
Qwen/Ollama integration
Streamlit mini-app
""".strip()

(
    OUTPUT_DIR
    / "09_README_XGBOOST.txt"
).write_text(
    readme,
    encoding="utf-8"
)


# ============================================================
# 15. CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 78)
print("SCOTT XGBOOST RESULTS")
print("=" * 78)

print(
    aggregate.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nALL MODEL COMPARISON:")
print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nXGBOOST EIRI ABLATION:")
if ablation.empty:
    print("Nessun risultato.")
else:
    print(
        ablation.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

print("\nXGBOOST BY PERIOD:")
print(
    period_metrics.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nBEST XGBOOST:")
print(f"Feature set = {best_feature_set}")
print(f"RMSE = {best_xgb['RMSE']:.4f}")
print(f"MAE  = {best_xgb['MAE']:.4f}")
print(f"R2   = {best_xgb['R2']:.4f}")

if not baselines.empty:
    naive = baselines.loc[
        baselines["model"]
        == "Naive persistence"
    ].iloc[0]

    delta = (
        naive["RMSE"]
        - best_xgb["RMSE"]
    )

    pct = (
        delta
        / naive["RMSE"]
        * 100
    )

    print("\nBEST XGBOOST vs NAIVE:")
    print(f"Naive RMSE = {naive['RMSE']:.4f}")
    print(
        f"RMSE improvement = "
        f"{delta:.4f} ({pct:.2f}%)"
    )

print("\nFINAL MODEL FOR NEXT MODULE:")
print(f"Feature set = {best_feature_set}")
print(f"Features = {len(best_features)}")
print(
    "Saved model: "
    f"{MODEL_DIR / 'scott_xgboost_model.joblib'}"
)

print("\nNext: 10_scott_explain.py")
