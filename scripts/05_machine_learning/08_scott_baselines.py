"""
08_scott_baselines.py
=====================
Benchmark predittivi per SCOTT.

OBIETTIVO
---------
Confrontare modelli semplici e robusti per prevedere:

    NEETRATE(i,t+1)

usando la walk-forward validation definita in 07_scott_dataset.py.

MODELLI
-------
1. Naive persistence:
       y_hat(t+1) = NEETRATE(t)

2. Ridge regression

3. Random Forest

PROTOCOLLO
----------
- expanding-window walk-forward validation;
- test target years: 2013-2023;
- imputazione e scaling stimati SOLO sul training fold;
- nessun random train/test split;
- metriche:
      MAE
      RMSE
      R2
- risultati globali e per anno;
- ablation semplice:
      con EIRI
      senza EIRI

IMPORTANTE
----------
Questo modulo NON sceglie ancora SCOTT v1.0.
Serve a stabilire benchmark credibili prima di XGBoost.
"""

from temporal_features import transform_fold
from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ============================================================
# 0. CONFIGURAZIONE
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
ID_COLS = ["GEO", "YEAR", "TARGET_YEAR"]

RANDOM_STATE = 42

# EIRI features da rimuovere nell'ablation "without EIRI".
EIRI_RELATED = {
    "EIRI_Z",
    "EIRI_LAG1",
    "EIRI_CHANGE_1Y",
}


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

# Teniamo solo feature effettivamente presenti nel dataset.
feature_cols = [c for c in feature_cols if c in df.columns]

if TARGET not in df.columns:
    raise KeyError(f"Target mancante: {TARGET}")

if "NEETRATE" not in feature_cols:
    raise KeyError(
        "NEETRATE(t) deve essere presente tra le feature "
        "per il benchmark naive."
    )

FEATURE_SETS = {
    "with_EIRI": feature_cols,
    "without_EIRI": [
        c for c in feature_cols
        if c not in EIRI_RELATED
    ],
}

print("=" * 76)
print("SCOTT BASELINES")
print("=" * 76)
print(f"Rows: {len(df)}")
print(f"Countries: {df['GEO'].nunique()}")
print(f"Features with EIRI: {len(FEATURE_SETS['with_EIRI'])}")
print(f"Features without EIRI: {len(FEATURE_SETS['without_EIRI'])}")


# ============================================================
# 2. HELPERS
# ============================================================

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def metrics_row(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def build_ridge_pipeline(alpha=1.0):
    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            Ridge(alpha=alpha)
        ),
    ])


def build_rf_pipeline():
    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "model",
            RandomForestRegressor(
                n_estimators=500,
                max_depth=None,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=1,
            )
        ),
    ])


# ============================================================
# 3. WALK-FORWARD VALIDATION
# ============================================================

prediction_rows = []
metric_rows = []

for _, fold in folds.iterrows():
    test_target_year = int(fold["test_target_year"])

    train = df.loc[
        df["TARGET_YEAR"] < test_target_year
    ].copy()

    test = df.loc[
        df["TARGET_YEAR"] == test_target_year
    ].copy()

    if train.empty or test.empty:
        continue

    y_train = train[TARGET]
    y_test = test[TARGET]

    # --------------------------------------------------------
    # 3A. NAIVE PERSISTENCE
    # --------------------------------------------------------

    naive_pred = test["NEETRATE"].to_numpy()

    naive_metrics = metrics_row(
        y_test,
        naive_pred
    )

    metric_rows.append({
        "model": "Naive persistence",
        "feature_set": "NEETRATE_t_only",
        "test_target_year": test_target_year,
        "N_train": len(train),
        "N_test": len(test),
        **naive_metrics,
    })

    for idx, pred in zip(test.index, naive_pred):
        prediction_rows.append({
            "GEO": test.loc[idx, "GEO"],
            "YEAR": int(test.loc[idx, "YEAR"]),
            "TARGET_YEAR": int(test.loc[idx, "TARGET_YEAR"]),
            "observed": test.loc[idx, TARGET],
            "predicted": pred,
            "model": "Naive persistence",
            "feature_set": "NEETRATE_t_only",
        })

    # --------------------------------------------------------
    # 3B. RIDGE + RANDOM FOREST
    # --------------------------------------------------------

    for feature_set_name, features in FEATURE_SETS.items():
        train_model, test_model = transform_fold(train, test)
        features = [c for c in features if train_model[c].notna().any()]
        X_train = train_model[features]
        X_test = test_model[features]

        models = {
            "Ridge": build_ridge_pipeline(alpha=1.0),
            "Random Forest": build_rf_pipeline(),
        }

        for model_name, model in models.items():
            model.fit(
                X_train,
                y_train
            )

            pred = model.predict(X_test)

            scores = metrics_row(
                y_test,
                pred
            )

            metric_rows.append({
                "model": model_name,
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
                    "TARGET_YEAR": int(test.loc[idx, "TARGET_YEAR"]),
                    "observed": test.loc[idx, TARGET],
                    "predicted": p,
                    "model": model_name,
                    "feature_set": feature_set_name,
                })


# ============================================================
# 4. EXPORT FOLD RESULTS
# ============================================================

predictions = pd.DataFrame(prediction_rows)
metrics = pd.DataFrame(metric_rows)

predictions["error"] = (
    predictions["predicted"]
    - predictions["observed"]
)

predictions["abs_error"] = predictions["error"].abs()
predictions["sq_error"] = predictions["error"] ** 2

predictions.to_csv(
    OUTPUT_DIR / "08_baseline_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

metrics.to_csv(
    OUTPUT_DIR / "08_baseline_metrics_by_year.csv",
    index=False
)


# ============================================================
# 5. AGGREGATE OUT-OF-SAMPLE METRICS
# ============================================================

aggregate_rows = []

for (model, feature_set), g in predictions.groupby(
    ["model", "feature_set"]
):
    scores = metrics_row(
        g["observed"],
        g["predicted"]
    )

    aggregate_rows.append({
        "model": model,
        "feature_set": feature_set,
        "N": len(g),
        "target_year_min": int(g["TARGET_YEAR"].min()),
        "target_year_max": int(g["TARGET_YEAR"].max()),
        **scores,
    })

aggregate = pd.DataFrame(
    aggregate_rows
).sort_values(
    ["RMSE", "MAE"]
)

aggregate.to_csv(
    OUTPUT_DIR / "08_baseline_metrics_overall.csv",
    index=False
)


# ============================================================
# 6. EIRI ABLATION SUMMARY
# ============================================================

ablation_rows = []

for model_name in ["Ridge", "Random Forest"]:
    with_row = aggregate[
        (aggregate["model"] == model_name)
        & (aggregate["feature_set"] == "with_EIRI")
    ]

    without_row = aggregate[
        (aggregate["model"] == model_name)
        & (aggregate["feature_set"] == "without_EIRI")
    ]

    if with_row.empty or without_row.empty:
        continue

    w = with_row.iloc[0]
    wo = without_row.iloc[0]

    ablation_rows.append({
        "model": model_name,
        "RMSE_with_EIRI": w["RMSE"],
        "RMSE_without_EIRI": wo["RMSE"],
        "RMSE_delta_with_minus_without": (
            w["RMSE"] - wo["RMSE"]
        ),
        "MAE_with_EIRI": w["MAE"],
        "MAE_without_EIRI": wo["MAE"],
        "MAE_delta_with_minus_without": (
            w["MAE"] - wo["MAE"]
        ),
        "R2_with_EIRI": w["R2"],
        "R2_without_EIRI": wo["R2"],
        "R2_delta_with_minus_without": (
            w["R2"] - wo["R2"]
        ),
    })

ablation = pd.DataFrame(ablation_rows)

ablation.to_csv(
    OUTPUT_DIR / "08_eiri_ablation_baselines.csv",
    index=False
)


# ============================================================
# 7. MODEL PERFORMANCE BY HISTORICAL PERIOD
# ============================================================

def period_label(year):
    if year <= 2019:
        return "Pre-Covid"
    if year <= 2021:
        return "Covid / transition"
    return "Post-invasion"

predictions["PERIOD"] = predictions[
    "TARGET_YEAR"
].apply(period_label)

period_rows = []

for (
    model,
    feature_set,
    period
), g in predictions.groupby(
    ["model", "feature_set", "PERIOD"]
):
    scores = metrics_row(
        g["observed"],
        g["predicted"]
    )

    period_rows.append({
        "model": model,
        "feature_set": feature_set,
        "period": period,
        "N": len(g),
        **scores,
    })

period_metrics = pd.DataFrame(period_rows)

period_metrics.to_csv(
    OUTPUT_DIR / "08_baseline_metrics_by_period.csv",
    index=False
)


# ============================================================
# 8. ERROR BY COUNTRY
# ============================================================

country_rows = []

for (
    model,
    feature_set,
    geo
), g in predictions.groupby(
    ["model", "feature_set", "GEO"]
):
    scores = metrics_row(
        g["observed"],
        g["predicted"]
    )

    country_rows.append({
        "model": model,
        "feature_set": feature_set,
        "GEO": geo,
        "N": len(g),
        **scores,
    })

country_metrics = pd.DataFrame(country_rows)

country_metrics.to_csv(
    OUTPUT_DIR / "08_baseline_metrics_by_country.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 9. FIGURE: OVERALL RMSE
# ============================================================

plot = aggregate.sort_values(
    "RMSE",
    ascending=True
).copy()

plot["label"] = (
    plot["model"]
    + " | "
    + plot["feature_set"]
)

fig, ax = plt.subplots(
    figsize=(9, 5.8)
)

ax.barh(
    plot["label"],
    plot["RMSE"]
)

ax.set_xlabel("Out-of-sample RMSE")
ax.set_ylabel("")
ax.set_title("SCOTT baseline comparison")
ax.grid(
    axis="x",
    alpha=.2
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "08_baseline_rmse_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_DIR / "08_baseline_rmse_comparison.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 10. FIGURE: RMSE BY TARGET YEAR
# ============================================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

for (
    model,
    feature_set
), g in metrics.groupby(
    ["model", "feature_set"]
):
    label = f"{model} | {feature_set}"

    ax.plot(
        g["test_target_year"],
        g["RMSE"],
        marker="o",
        label=label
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
ax.set_title("SCOTT baseline performance over time")
ax.legend(
    frameon=False,
    fontsize=8
)
ax.grid(
    axis="y",
    alpha=.2
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "08_baseline_rmse_by_year.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_DIR / "08_baseline_rmse_by_year.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 11. FIGURE: OBSERVED vs PREDICTED
# ============================================================

best_row = aggregate.iloc[0]

best_model = best_row["model"]
best_feature_set = best_row["feature_set"]

best_pred = predictions[
    (predictions["model"] == best_model)
    & (
        predictions["feature_set"]
        == best_feature_set
    )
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
    f"Best baseline: {best_model} | {best_feature_set}"
)

ax.grid(alpha=.2)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "08_best_baseline_observed_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_DIR / "08_best_baseline_observed_vs_predicted.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 12. FINAL-FOLD MODEL EXPORT FOR PROTOTYPING
# ============================================================

# Questi modelli NON sono ancora SCOTT v1.0.
# Li salviamo solo per prototipazione e confronto.
#
# Training su tutti i target < 2023.
# Test finale 2023 rimane out-of-sample nel report.

final_train = df.loc[
    df["TARGET_YEAR"] < 2023
].copy()

for feature_set_name, features in FEATURE_SETS.items():
    final_model_train, _ = transform_fold(final_train, final_train.iloc[:0])
    features = [c for c in features if final_model_train[c].notna().any()]
    X = final_model_train[features]
    y = final_train[TARGET]

    ridge = build_ridge_pipeline(alpha=1.0)
    ridge.fit(X, y)

    rf = build_rf_pipeline()
    rf.fit(X, y)

    joblib.dump(
        ridge,
        MODEL_DIR / f"baseline_ridge_{feature_set_name}.joblib"
    )

    joblib.dump(
        rf,
        MODEL_DIR / f"baseline_rf_{feature_set_name}.joblib"
    )


# ============================================================
# 13. README
# ============================================================

readme = """
SCOTT BASELINE BENCHMARKS
=========================

MODELS
------
1. Naive persistence:
       prediction(t+1) = NEETRATE(t)

2. Ridge regression

3. Random Forest

VALIDATION
----------
Expanding-window walk-forward validation.

Test target years:
    2013-2023

No random train/test split is used.

PREPROCESSING
-------------
Ridge:
    median imputation -> standardization -> Ridge

Random Forest:
    median imputation -> Random Forest

All imputation/scaling parameters are estimated inside each
training fold only.

ABLATION
--------
Each ML baseline is tested:
    - with EIRI;
    - without EIRI.

EIRI-related features removed in the no-EIRI condition:
    EIRI_Z
    EIRI_LAG1
    EIRI_CHANGE_1Y

INTERPRETATION
--------------
The naive persistence model is a critical benchmark because
NEETRATE exhibits strong temporal persistence.

A more complex model should not be considered useful merely
because it has a high R2. It should improve genuinely
out-of-sample performance relative to persistence.

NEXT
----
09_scott_xgboost.py
""".strip()

(
    OUTPUT_DIR
    / "08_README_BASELINES.txt"
).write_text(
    readme,
    encoding="utf-8"
)


# ============================================================
# 14. CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 76)
print("SCOTT BASELINE RESULTS")
print("=" * 76)

print(
    aggregate.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nEIRI ablation:")
if ablation.empty:
    print("Nessun risultato.")
else:
    print(
        ablation.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

print("\nPerformance by historical period:")
print(
    period_metrics.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nBest baseline:")
print(
    f"{best_model} | {best_feature_set}"
)
print(
    f"RMSE = {best_row['RMSE']:.4f}"
)
print(
    f"MAE  = {best_row['MAE']:.4f}"
)
print(
    f"R2   = {best_row['R2']:.4f}"
)

naive_row = aggregate[
    aggregate["model"] == "Naive persistence"
].iloc[0]

print("\nNaive persistence:")
print(
    f"RMSE = {naive_row['RMSE']:.4f}"
)
print(
    f"MAE  = {naive_row['MAE']:.4f}"
)
print(
    f"R2   = {naive_row['R2']:.4f}"
)

rmse_gain = (
    naive_row["RMSE"]
    - best_row["RMSE"]
)

rmse_gain_pct = (
    rmse_gain
    / naive_row["RMSE"]
    * 100
)

print("\nBest baseline vs naive:")
print(
    f"RMSE improvement = "
    f"{rmse_gain:.4f} "
    f"({rmse_gain_pct:.2f}%)"
)

print("\nOutput:")
print(OUTPUT_DIR)

