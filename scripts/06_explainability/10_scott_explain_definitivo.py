"""
10_scott_explain.py
===================
SCOTT Explain: interpretazione strutturale con XGBoost + SHAP.

Scopo
-----
SCOTT Predict e SCOTT Explain hanno ruoli distinti:

- Predict: benchmark one-year-ahead; la persistence resta il riferimento.
- Explain: usa SOLO covariate strutturali, senza NEET corrente/lag
  e senza EIRI o INAC, per descrivere quali condizioni contribuiscono alla
  previsione strutturale di NEETRATE(t+1).

Il modello Explain viene riaddestrato separatamente. Gli output SHAP
sono descrittivi/predittivi, NON effetti causali.

Input
-----
scott/data/SCOTT_DATASET.csv
scott/data/SCOTT_FEATURE_MANIFEST.csv

Output
------
scott/explain/
scott/models/scott_explain_*.joblib/json
"""

from pathlib import Path
import sys
import json
import joblib
import warnings
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "05_machine_learning"))
from temporal_features import transform_fold

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import shap
except ImportError:
    print("ERRORE: SHAP non installato.")
    print("Installa con: py -m pip install shap")
    sys.exit(1)

try:
    from xgboost import XGBRegressor, DMatrix
except ImportError:
    print("ERRORE: xgboost non installato.")
    print("Installa con: py -m pip install xgboost")
    sys.exit(1)


# ============================================================
# 0. PATHS / CONFIG
# ============================================================

ROOT = Path(__file__).resolve().parent
SCOTT_DIR = ROOT.parents[1] / "outputs" / "scott"
DATA_DIR = SCOTT_DIR / "data"
OUTPUT_DIR = SCOTT_DIR / "explain"
MODEL_DIR = SCOTT_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DATA_FILE = DATA_DIR / "SCOTT_DATASET.csv"
MANIFEST_FILE = DATA_DIR / "SCOTT_FEATURE_MANIFEST.csv"
TUNING_FILE = SCOTT_DIR / "ablation" / "09_xgboost_tuning_by_fold.csv"

for f in [DATA_FILE, MANIFEST_FILE, TUNING_FILE]:
    if not f.exists():
        print(f"ERRORE: file non trovato: {f}")
        sys.exit(1)

TARGET = "TARGET_NEETRATE_T1"
RANDOM_STATE = 42

EIRI_RELATED = {"EIRI_Z", "EIRI_LAG1", "EIRI_CHANGE_1Y"}
CURRENT_NEET_RELATED = {"NEETRATE", "NEET_LAG1", "NEET_CHANGE_1Y"}
EXCLUDED_PROXIES = {"INAC"}
FEATURE_SET = "B_no_INAC"

DEFAULT_PARAMS = {
    "n_estimators": 250,
    "max_depth": 2,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1,
}


# ============================================================
# 1. LOAD
# ============================================================

df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
manifest = pd.read_csv(MANIFEST_FILE)

df["YEAR"] = pd.to_numeric(df["YEAR"], errors="coerce")
df["TARGET_YEAR"] = pd.to_numeric(df["TARGET_YEAR"], errors="coerce")

main_features = manifest.loc[
    manifest["used_in_main_SCOTT"] == True, "feature"
].tolist()
main_features = [c for c in main_features if c in df.columns]

STRUCTURAL_FEATURES = [
    c for c in main_features
    if c not in EIRI_RELATED
    and c not in CURRENT_NEET_RELATED
    and c not in EXCLUDED_PROXIES
]

# Explain model: train through target 2022, keeping 2023 as an external
# descriptive check consistent with the previous module.
train = df.loc[df["TARGET_YEAR"] < 2023].copy()
test_2023 = df.loc[df["TARGET_YEAR"] == 2023].copy()
train, test_2023 = transform_fold(train, test_2023)
df = pd.concat([train, test_2023]).sort_index()

# Drop only columns wholly unavailable in the training history.
STRUCTURAL_FEATURES = [
    c for c in STRUCTURAL_FEATURES
    if train[c].notna().any()
]

print("=" * 78)
print("SCOTT EXPLAIN")
print("=" * 78)
print(f"Dataset rows: {len(df)}")
print(f"Training rows (target < 2023): {len(train)}")
print(f"2023 holdout rows: {len(test_2023)}")
print(f"Structural features: {len(STRUCTURAL_FEATURES)}")
print(", ".join(STRUCTURAL_FEATURES))


# ============================================================
# 2. RECOVER B ABLATION PARAMETERS
# ============================================================

# Modal configuration from the validated B walk-forward tuning.
tuning = pd.read_csv(TUNING_FILE)
b = tuning.loc[tuning["feature_set"] == FEATURE_SET].copy()
if sorted(b["test_target_year"].tolist()) != list(range(2013, 2024)) or b["best_params_json"].isna().any():
    raise RuntimeError("Missing or incomplete B ablation tuning.")
modes = b["best_params_json"].value_counts()
params = json.loads(modes.index[0])
assert len(STRUCTURAL_FEATURES) == 19
print(f"Modal configuration: {modes.iloc[0]}/11 folds")

print("\nExplain model parameters:")
print(json.dumps(params, indent=2, sort_keys=True))


# ============================================================
# 3. FIT STRUCTURAL MODEL
# ============================================================

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(train[STRUCTURAL_FEATURES])
y_train = train[TARGET].to_numpy()

model = XGBRegressor(
    objective="reg:squarederror",
    random_state=RANDOM_STATE,
    n_jobs=1,
    eval_metric="rmse",
    tree_method="hist",
    reg_alpha=0.0,
    reg_lambda=1.0,
    **params,
)

model.fit(X_train, y_train)

joblib.dump(imputer, MODEL_DIR / "scott_explain_imputer.joblib")
joblib.dump(model, MODEL_DIR / "scott_explain_model.joblib")

(MODEL_DIR / "scott_explain_features.json").write_text(
    json.dumps(STRUCTURAL_FEATURES, indent=2),
    encoding="utf-8"
)
(MODEL_DIR / "scott_explain_params.json").write_text(
    json.dumps(params, indent=2, sort_keys=True),
    encoding="utf-8"
)


# ============================================================
# 4. 2023 CHECK
# ============================================================

check = {}

if len(test_2023):
    X_test = imputer.transform(test_2023[STRUCTURAL_FEATURES])
    pred_test = model.predict(X_test)
    y_test = test_2023[TARGET].to_numpy()

    check = {
        "N": len(test_2023),
        "MAE": float(mean_absolute_error(y_test, pred_test)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred_test))),
        "R2": float(r2_score(y_test, pred_test)),
    }

    pd.DataFrame({
        "GEO": test_2023["GEO"].values,
        "feature_year": test_2023["YEAR"].astype(int).values,
        "target_year": test_2023["TARGET_YEAR"].astype(int).values,
        "observed_NEETRATE": y_test,
        "predicted_NEETRATE": pred_test,
    }).to_csv(
        OUTPUT_DIR / "10_structural_2023_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 5. SHAP ON THE FULL EXPLAINABLE FRAME
# ============================================================

# Use the single fitted structural model to obtain a coherent explanatory
# surface. SHAP values explain this model's predictions, not causal effects.
X_all = imputer.transform(df[STRUCTURAL_FEATURES])
X_all_df = pd.DataFrame(
    X_all,
    columns=STRUCTURAL_FEATURES,
    index=df.index
)

# Native TreeSHAP: identical computation to the ablation module.
contributions = model.get_booster().predict(DMatrix(X_all), pred_contribs=True)
shap_values = contributions[:, :-1]
base_value = float(contributions[0, -1])
pred_all = model.predict(X_all)
np.testing.assert_allclose(contributions.sum(axis=1), pred_all, atol=1e-4)
np.testing.assert_allclose(contributions[:, -1], base_value, atol=1e-6)


# ============================================================
# 6. GLOBAL IMPORTANCE
# ============================================================

mean_abs = np.abs(shap_values).mean(axis=0)
mean_signed = shap_values.mean(axis=0)

global_importance = pd.DataFrame({
    "feature": STRUCTURAL_FEATURES,
    "mean_abs_SHAP": mean_abs,
    "mean_signed_SHAP": mean_signed,
}).sort_values("mean_abs_SHAP", ascending=False)

global_importance["rank"] = np.arange(1, len(global_importance) + 1)

global_importance.to_csv(
    OUTPUT_DIR / "10_global_shap_importance.csv",
    index=False,
    encoding="utf-8-sig"
)

fig, ax = plt.subplots(figsize=(9, 7))
plot = global_importance.sort_values("mean_abs_SHAP")
ax.barh(plot["feature"], plot["mean_abs_SHAP"])
ax.set_xlabel("Mean |SHAP value|")
ax.set_ylabel("")
ax.set_title("SCOTT Explain – global structural importance (no INAC)")
ax.grid(axis="x", alpha=.2)
fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "10_global_shap_importance.png",
    dpi=300, bbox_inches="tight"
)
fig.savefig(
    OUTPUT_DIR / "10_global_shap_importance.pdf",
    bbox_inches="tight"
)
plt.close(fig)


# ============================================================
# 7. SHAP SUMMARY / DIRECTION
# ============================================================

# Native SHAP beeswarm: feature value + direction of contribution.
plt.figure(figsize=(10, 8))
shap.summary_plot(
    shap_values,
    X_all_df,
    feature_names=STRUCTURAL_FEATURES,
    show=False,
    max_display=min(20, len(STRUCTURAL_FEATURES))
)
plt.title("SCOTT Explain – SHAP summary")
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "10_shap_summary_beeswarm.png",
    dpi=300, bbox_inches="tight"
)
plt.savefig(
    OUTPUT_DIR / "10_shap_summary_beeswarm.pdf",
    bbox_inches="tight"
)
plt.close()

# Direction table based on empirical association between feature values
# and their SHAP contributions. This is descriptive, not causal.
direction_rows = []
for j, feature in enumerate(STRUCTURAL_FEATURES):
    vals = X_all_df[feature].to_numpy()
    sv = shap_values[:, j]

    if np.std(vals) == 0 or np.std(sv) == 0:
        corr = np.nan
    else:
        corr = np.corrcoef(vals, sv)[0, 1]

    direction_rows.append({
        "feature": feature,
        "corr_feature_value_with_SHAP": corr,
        "interpretation": (
            "higher values tend to increase predicted NEETRATE"
            if pd.notna(corr) and corr > 0.10 else
            "higher values tend to decrease predicted NEETRATE"
            if pd.notna(corr) and corr < -0.10 else
            "non-monotonic / weak directional pattern"
        )
    })

direction = pd.DataFrame(direction_rows).merge(
    global_importance[["feature", "mean_abs_SHAP", "rank"]],
    on="feature",
    how="left"
).sort_values("rank")

direction.to_csv(
    OUTPUT_DIR / "10_shap_direction_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 8. PERIOD-SPECIFIC IMPORTANCE
# ============================================================

def period_label(target_year):
    if target_year <= 2019:
        return "Pre-Covid"
    if target_year <= 2021:
        return "Covid / transition"
    return "Post-invasion"

periods = df["TARGET_YEAR"].apply(period_label)

period_rows = []

for period in periods.dropna().unique():
    mask = (periods == period).to_numpy()
    sv = shap_values[mask]

    for j, feature in enumerate(STRUCTURAL_FEATURES):
        period_rows.append({
            "period": period,
            "feature": feature,
            "mean_abs_SHAP": float(np.abs(sv[:, j]).mean()),
            "mean_signed_SHAP": float(sv[:, j].mean()),
            "N": int(mask.sum()),
        })

period_importance = pd.DataFrame(period_rows)
period_importance["rank_within_period"] = (
    period_importance.groupby("period")["mean_abs_SHAP"]
    .rank(method="first", ascending=False)
)

period_importance.to_csv(
    OUTPUT_DIR / "10_shap_importance_by_period.csv",
    index=False,
    encoding="utf-8-sig"
)

# Top 10 features per period (absolute SHAP, not normalized).
top_union = (
    period_importance.loc[period_importance["rank_within_period"] <= 10, "feature"]
    .drop_duplicates()
    .tolist()
)

pivot = period_importance[
    period_importance["feature"].isin(top_union)
].pivot(
    index="feature",
    columns="period",
    values="mean_abs_SHAP"
)

pivot.to_csv(
    OUTPUT_DIR / "10_shap_importance_by_period_pivot.csv",
    encoding="utf-8-sig"
)


# ============================================================
# 9. LOCAL COUNTRY-YEAR EXPLANATIONS
# ============================================================

local_rows = []
qwen_records = []

for pos, (idx, row) in enumerate(df.iterrows()):
    sv = shap_values[pos]
    pred = float(pred_all[pos])

    contrib = pd.DataFrame({
        "feature": STRUCTURAL_FEATURES,
        "feature_value": X_all_df.iloc[pos].values,
        "shap_value": sv,
    })

    contrib["abs_shap"] = contrib["shap_value"].abs()
    contrib = contrib.sort_values("abs_shap", ascending=False)

    for rank, (_, r) in enumerate(contrib.iterrows(), start=1):
        local_rows.append({
            "GEO": row["GEO"],
            "feature_year": int(row["YEAR"]),
            "target_year": int(row["TARGET_YEAR"]),
            "predicted_NEETRATE": pred,
            "observed_target_NEETRATE": row[TARGET],
            "base_value": base_value,
            "rank": rank,
            "feature": r["feature"],
            "feature_value": r["feature_value"],
            "shap_value": r["shap_value"],
            "abs_shap": r["abs_shap"],
            "direction": (
                "upward" if r["shap_value"] > 0
                else "downward" if r["shap_value"] < 0
                else "neutral"
            ),
        })

    upward = contrib.loc[contrib["shap_value"] > 0].head(5)
    downward = contrib.loc[contrib["shap_value"] < 0].head(5)

    qwen_records.append({
        "country": row["GEO"],
        "feature_year": int(row["YEAR"]),
        "target_year": int(row["TARGET_YEAR"]),
        "predicted_neetrate": round(pred, 4),
        "observed_target_neetrate": (
            None if pd.isna(row[TARGET]) else round(float(row[TARGET]), 4)
        ),
        "model_baseline": round(base_value, 4),
        "main_upward_drivers": [
            {
                "feature": r["feature"],
                "value": round(float(r["feature_value"]), 4),
                "shap": round(float(r["shap_value"]), 4),
            }
            for _, r in upward.iterrows()
        ],
        "main_downward_drivers": [
            {
                "feature": r["feature"],
                "value": round(float(r["feature_value"]), 4),
                "shap": round(float(r["shap_value"]), 4),
            }
            for _, r in downward.iterrows()
        ],
        "interpretation_guardrail":
            "SHAP contributions explain the model prediction; they are not causal effects."
    })

local = pd.DataFrame(local_rows)
local.to_csv(
    OUTPUT_DIR / "10_local_shap_country_year.csv",
    index=False,
    encoding="utf-8-sig"
)

with open(
    OUTPUT_DIR / "10_qwen_context_country_year.jsonl",
    "w",
    encoding="utf-8"
) as f:
    for record in qwen_records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ============================================================
# 10. MACHINE-READABLE GLOBAL CONTEXT FOR QWEN / APP
# ============================================================

global_context = {
    "system": "SCOTT Explain",
    "model": "XGBoost structural-only",
    "feature_set": FEATURE_SET,
    "excluded_proxies": sorted(EXCLUDED_PROXIES),
    "target": "NEETRATE one year ahead",
    "feature_year_min": int(df["YEAR"].min()),
    "feature_year_max": int(df["YEAR"].max()),
    "target_year_min": int(df["TARGET_YEAR"].min()),
    "target_year_max": int(df["TARGET_YEAR"].max()),
    "n_features": len(STRUCTURAL_FEATURES),
    "features": STRUCTURAL_FEATURES,
    "base_value": base_value,
    "holdout_2023_check": check,
    "training_target_year_max": 2022,
    "explanation_scope": "Single fitted model on full frame; historical explanations are retrospective, not walk-forward predictions.",
    "global_importance": global_importance[
        ["rank", "feature", "mean_abs_SHAP", "mean_signed_SHAP"]
    ].to_dict(orient="records"),
    "direction_summary": direction[
        ["feature", "corr_feature_value_with_SHAP", "interpretation"]
    ].to_dict(orient="records"),
    "guardrails": [
        "SCOTT Explain is predictive/descriptive, not causal.",
        "SHAP values explain model output, not real-world causal effects.",
        "Qwen must verbalize supplied quantitative results and must not invent missing statistics."
    ]
}

(OUTPUT_DIR / "10_qwen_global_context.json").write_text(
    json.dumps(global_context, indent=2, ensure_ascii=False),
    encoding="utf-8"
)


# ============================================================
# 11. README / SPECIFICATION
# ============================================================

readme = """
SCOTT EXPLAIN
=============

PURPOSE
-------
SCOTT Explain is distinct from SCOTT Predict.

SCOTT Predict evaluates one-year-ahead forecast accuracy and showed that
naive persistence is the strongest overall benchmark.

SCOTT Explain instead estimates a structural XGBoost model excluding:
- current NEETRATE;
- NEET lags / NEET change;
- EIRI and EIRI-derived features;
- INAC (potential overlap with the NEET definition).

WHY
---
The aim is to identify which observed socioeconomic conditions contribute
most strongly to the model's predicted next-year NEET vulnerability.

SHAP
----
SHAP values decompose a model prediction around its expected prediction.

Positive SHAP:
    pushes predicted NEETRATE upward.

Negative SHAP:
    pushes predicted NEETRATE downward.

IMPORTANT:
SHAP values are NOT causal effects.
Historical explanations use one model fitted through target 2022.
AROPE uses the same training-cutoff harmonization as the B ablation.
The 2023 check is for the modal-parameter Explain model, not the fold-specific B model.

QWEN
----
The JSON/JSONL outputs are intended as grounded context for the later
Qwen/Ollama layer. Qwen should explain the computed outputs rather than
performing its own statistical inference.

FILES
-----
10_global_shap_importance.csv
10_shap_direction_summary.csv
10_shap_importance_by_period.csv
10_local_shap_country_year.csv
10_qwen_global_context.json
10_qwen_context_country_year.jsonl

NEXT
----
11_scott_qwen.py
then Streamlit mini-app.
""".strip()

(OUTPUT_DIR / "10_README_SCOTT_EXPLAIN.txt").write_text(
    readme,
    encoding="utf-8"
)


# ============================================================
# 12. CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 78)
print("SCOTT EXPLAIN RESULTS")
print("=" * 78)

if check:
    print("\nStructural model – 2023 holdout check:")
    print(f"N    = {check['N']}")
    print(f"MAE  = {check['MAE']:.4f}")
    print(f"RMSE = {check['RMSE']:.4f}")
    print(f"R2   = {check['R2']:.4f}")

print("\nGLOBAL SHAP IMPORTANCE:")
print(
    global_importance.head(15).to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nDIRECTION SUMMARY:")
print(
    direction.head(15).to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nTOP 5 FEATURES BY PERIOD:")
for period in ["Pre-Covid", "Covid / transition", "Post-invasion"]:
    g = period_importance.loc[
        period_importance["period"] == period
    ].sort_values("mean_abs_SHAP").tail(5).sort_values(
        "mean_abs_SHAP", ascending=False
    )

    if len(g):
        print(f"\n{period}:")
        print(
            g[["feature", "mean_abs_SHAP", "mean_signed_SHAP"]]
            .to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}"
            )
        )

print("\nQwen-ready outputs:")
print(OUTPUT_DIR / "10_qwen_global_context.json")
print(OUTPUT_DIR / "10_qwen_context_country_year.jsonl")

print("\nOutput directory:")
print(OUTPUT_DIR)

