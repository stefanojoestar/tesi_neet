"""
12_scott_forecast_2030.py
=========================
SCOTT Forecast 2030: multi-horizon validation + long-horizon projection.

PURPOSE
-------
Extend the existing SCOTT one-step framework without modifying scripts 07-09.

This module does two things:

1. MULTI-HORIZON BACKTEST
   Evaluate forecasting accuracy for horizons h = 1,...,7 using only
   historical information available at the forecast origin.

2. FORECAST 2024-2030
   Produce a country-level baseline trajectory from the latest observed
   NEETRATE values using the model family that performs best by horizon.

IMPORTANT
---------
This script is deliberately conservative.

- It does NOT recursively feed future socioeconomic covariates into XGBoost.
- It does NOT invent future values of GDP, UNEMP, INAC, etc.
- Therefore the long-horizon forecast is built from time-series/persistence
  benchmarks that can be evaluated honestly at h = 1,...,7.

XGBoost remains part of SCOTT Predict/Explain, but this module asks a
different question: what is defensible for 2024-2030 forecasting?

INPUT
-----
Master_Panel_auto.xlsx

OUTPUT
------
scott/forecast2030/
"""

from pathlib import Path
import sys
import math
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# 0. CONFIG
# ============================================================

ROOT = Path(__file__).resolve().parent

SCOTT_DIR = ROOT.parents[1] / "outputs" / "scott"
OUTDIR = SCOTT_DIR / "forecast2030"
OUTDIR.mkdir(parents=True, exist_ok=True)

MASTER_FILE = ROOT.parents[1] / "data" / "Master_Panel_TEST_VALIDATO.xlsx"

SHEET = "Panel"
TARGET = "NEETRATE"

MAX_HORIZON = 7
FIRST_ORIGIN_YEAR = 2012
LAST_OBS_YEAR = 2023
FORECAST_YEARS = list(range(2024, 2031))

# Minimum observations required for local trend models
MIN_HISTORY = 5

# Rolling windows for alternative trend models
TREND_WINDOWS = [5, 8]


# ============================================================
# 1. LOAD PANEL
# ============================================================

panel = pd.read_excel(
    MASTER_FILE,
    sheet_name=SHEET
)

required = ["GEO", "YEAR", TARGET]
missing = [c for c in required if c not in panel.columns]
if missing:
    raise KeyError(f"Colonne mancanti: {missing}")

panel["YEAR"] = pd.to_numeric(panel["YEAR"], errors="coerce")
panel[TARGET] = pd.to_numeric(panel[TARGET], errors="coerce")

panel = panel.sort_values(["GEO", "YEAR"]).reset_index(drop=True)

print("=" * 80)
print("SCOTT FORECAST 2030")
print("=" * 80)
print(f"Master panel: {MASTER_FILE.name}")
print(f"Rows: {len(panel)}")
print(f"Countries: {panel['GEO'].nunique()}")
print(f"Period: {int(panel['YEAR'].min())}-{int(panel['YEAR'].max())}")


# ============================================================
# 2. HELPERS
# ============================================================

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": rmse(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan,
    }


def get_country_history(df, geo, end_year):
    return (
        df.loc[
            (df["GEO"] == geo)
            & (df["YEAR"] <= end_year)
            & (df[TARGET].notna()),
            ["YEAR", TARGET]
        ]
        .sort_values("YEAR")
        .copy()
    )


def forecast_persistence(history, horizon):
    if history.empty:
        return np.nan
    return float(history[TARGET].iloc[-1])


def forecast_drift(history, horizon):
    """
    Random walk with drift:
        y_T+h = y_T + h * (y_T - y_1)/(T-1)
    """
    if len(history) < 2:
        return forecast_persistence(history, horizon)

    y_first = float(history[TARGET].iloc[0])
    y_last = float(history[TARGET].iloc[-1])
    t_span = float(history["YEAR"].iloc[-1] - history["YEAR"].iloc[0])

    if t_span <= 0:
        return y_last

    drift = (y_last - y_first) / t_span
    return y_last + horizon * drift


def forecast_linear_trend(history, horizon, window=None):
    """
    Linear trend estimated only on information available at the forecast origin.
    Optionally uses the last `window` observed years.
    """
    h = history.copy()

    if window is not None:
        h = h.tail(window)

    if len(h) < MIN_HISTORY:
        return forecast_drift(history, horizon)

    X = h[["YEAR"]].to_numpy()
    y = h[TARGET].to_numpy()

    model = LinearRegression()
    model.fit(X, y)

    future_year = int(history["YEAR"].iloc[-1]) + horizon
    return float(model.predict([[future_year]])[0])


MODEL_FUNCS = {
    "Persistence": lambda hist, h: forecast_persistence(hist, h),
    "Drift": lambda hist, h: forecast_drift(hist, h),
    "Linear trend full": lambda hist, h: forecast_linear_trend(hist, h, None),
    "Linear trend 5y": lambda hist, h: forecast_linear_trend(hist, h, 5),
    "Linear trend 8y": lambda hist, h: forecast_linear_trend(hist, h, 8),
}


# ============================================================
# 3. MULTI-HORIZON BACKTEST
# ============================================================

prediction_rows = []

countries = sorted(panel["GEO"].dropna().unique())

for origin_year in range(FIRST_ORIGIN_YEAR, LAST_OBS_YEAR):
    for horizon in range(1, MAX_HORIZON + 1):
        target_year = origin_year + horizon

        if target_year > LAST_OBS_YEAR:
            continue

        for geo in countries:
            hist = get_country_history(panel, geo, origin_year)

            observed_row = panel.loc[
                (panel["GEO"] == geo)
                & (panel["YEAR"] == target_year)
            ]

            if hist.empty or observed_row.empty:
                continue

            observed = observed_row[TARGET].iloc[0]

            if pd.isna(observed):
                continue

            for model_name, fn in MODEL_FUNCS.items():
                pred = fn(hist, horizon)

                if pd.isna(pred):
                    continue

                prediction_rows.append({
                    "GEO": geo,
                    "origin_year": origin_year,
                    "horizon": horizon,
                    "target_year": target_year,
                    "observed": float(observed),
                    "predicted": float(pred),
                    "model": model_name,
                })

preds = pd.DataFrame(prediction_rows)

if preds.empty:
    raise RuntimeError("Nessuna previsione prodotta nel backtest.")

preds["error"] = preds["predicted"] - preds["observed"]
preds["abs_error"] = preds["error"].abs()
preds["sq_error"] = preds["error"] ** 2

preds.to_csv(
    OUTDIR / "12_multihorizon_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 4. METRICS BY HORIZON
# ============================================================

metric_rows = []

for (model, horizon), g in preds.groupby(["model", "horizon"]):
    s = metrics(g["observed"], g["predicted"])

    metric_rows.append({
        "model": model,
        "horizon": int(horizon),
        "N": len(g),
        "origin_year_min": int(g["origin_year"].min()),
        "origin_year_max": int(g["origin_year"].max()),
        **s,
    })

metrics_by_h = pd.DataFrame(metric_rows).sort_values(
    ["horizon", "RMSE", "MAE"]
)

metrics_by_h.to_csv(
    OUTDIR / "12_metrics_by_horizon.csv",
    index=False
)


# ============================================================
# 5. BEST MODEL BY HORIZON
# ============================================================

best_by_h = (
    metrics_by_h
    .sort_values(["horizon", "RMSE", "MAE"])
    .groupby("horizon", as_index=False)
    .first()
)

best_by_h.to_csv(
    OUTDIR / "12_best_model_by_horizon.csv",
    index=False
)


# ============================================================
# 6. OVERALL METRICS
# ============================================================

overall_rows = []

for model, g in preds.groupby("model"):
    s = metrics(g["observed"], g["predicted"])

    overall_rows.append({
        "model": model,
        "N": len(g),
        **s,
    })

overall = pd.DataFrame(overall_rows).sort_values("RMSE")

overall.to_csv(
    OUTDIR / "12_metrics_overall.csv",
    index=False
)


# ============================================================
# 7. EMPIRICAL ERROR DISTRIBUTION BY HORIZON
# ============================================================

error_rows = []

for horizon, g in preds.groupby("horizon"):
    # Use the best model at this horizon.
    best_model = best_by_h.loc[
        best_by_h["horizon"] == horizon,
        "model"
    ].iloc[0]

    gb = g.loc[g["model"] == best_model].copy()

    abs_err = gb["abs_error"].to_numpy()
    signed_err = gb["error"].to_numpy()

    error_rows.append({
        "horizon": int(horizon),
        "best_model": best_model,
        "N": len(gb),
        "MAE": float(np.mean(abs_err)),
        "RMSE": float(np.sqrt(np.mean(signed_err ** 2))),
        "error_q10": float(np.quantile(signed_err, 0.10)),
        "error_q25": float(np.quantile(signed_err, 0.25)),
        "error_q50": float(np.quantile(signed_err, 0.50)),
        "error_q75": float(np.quantile(signed_err, 0.75)),
        "error_q90": float(np.quantile(signed_err, 0.90)),
    })

error_profile = pd.DataFrame(error_rows)

error_profile.to_csv(
    OUTDIR / "12_error_profile_by_horizon.csv",
    index=False
)


# ============================================================
# 8. FORECAST 2024-2030
# ============================================================

forecast_rows = []

for geo in countries:
    hist = get_country_history(panel, geo, LAST_OBS_YEAR)

    if hist.empty:
        continue
    actual_last_year = int(hist["YEAR"].iloc[-1])

    if actual_last_year != LAST_OBS_YEAR:
        print(
            f"[SKIP] {geo}: ultimo NEETRATE disponibile "
            f"nel {actual_last_year}, non nel {LAST_OBS_YEAR}"
        )
        continue

    last_obs = float(hist[TARGET].iloc[-1])

    for year in FORECAST_YEARS:
        horizon = year - LAST_OBS_YEAR

        best_row = best_by_h.loc[
            best_by_h["horizon"] == horizon
        ]

        if best_row.empty:
            continue

        model_name = best_row["model"].iloc[0]
        pred = MODEL_FUNCS[model_name](hist, horizon)

        err_row = error_profile.loc[
            error_profile["horizon"] == horizon
        ].iloc[0]

        # Empirical 80% prediction band based on historical signed errors.
        # If error = pred - obs, then obs ≈ pred - error.
        lower = pred - err_row["error_q90"]
        upper = pred - err_row["error_q10"]

        # Keep NEETRATE forecasts within meaningful percentage bounds.
        pred_clip = float(np.clip(pred, 0, 100))
        lower_clip = float(np.clip(lower, 0, 100))
        upper_clip = float(np.clip(upper, 0, 100))

        forecast_rows.append({
            "GEO": geo,
            "last_observed_year": LAST_OBS_YEAR,
            "last_observed_NEETRATE": last_obs,
            "forecast_year": year,
            "horizon": horizon,
            "selected_model": model_name,
            "forecast_NEETRATE": pred_clip,
            "lower_80": min(lower_clip, upper_clip),
            "upper_80": max(lower_clip, upper_clip),
            "backtest_RMSE_at_h": float(best_row["RMSE"].iloc[0]),
            "backtest_MAE_at_h": float(best_row["MAE"].iloc[0]),
        })

forecast = pd.DataFrame(forecast_rows)

forecast.to_csv(
    OUTDIR / "12_SCOTT_FORECAST_2024_2030.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 9. COUNTRY SUMMARY 2030
# ============================================================

summary_2030 = (
    forecast.loc[forecast["forecast_year"] == 2030]
    .copy()
)

summary_2030["change_vs_2023_pp"] = (
    summary_2030["forecast_NEETRATE"]
    - summary_2030["last_observed_NEETRATE"]
)

summary_2030 = summary_2030.sort_values(
    "forecast_NEETRATE",
    ascending=False
)

summary_2030.to_csv(
    OUTDIR / "12_SCOTT_2030_COUNTRY_SUMMARY.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 10. FIGURE: RMSE BY HORIZON
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

for model, g in metrics_by_h.groupby("model"):
    ax.plot(
        g["horizon"],
        g["RMSE"],
        marker="o",
        label=model
    )

ax.set_xlabel("Forecast horizon (years)")
ax.set_ylabel("RMSE")
ax.set_title("SCOTT Forecast 2030 – multi-horizon backtest")
ax.set_xticks(range(1, MAX_HORIZON + 1))
ax.legend(frameon=False)
ax.grid(axis="y", alpha=.2)

fig.tight_layout()
fig.savefig(
    OUTDIR / "12_rmse_by_horizon.png",
    dpi=300,
    bbox_inches="tight"
)
fig.savefig(
    OUTDIR / "12_rmse_by_horizon.pdf",
    bbox_inches="tight"
)
plt.close(fig)


# ============================================================
# 11. FIGURE: BEST MODEL BY HORIZON
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5.5))

ax.bar(
    best_by_h["horizon"].astype(str),
    best_by_h["RMSE"]
)

for i, row in best_by_h.reset_index(drop=True).iterrows():
    ax.text(
        i,
        row["RMSE"],
        row["model"],
        ha="center",
        va="bottom",
        rotation=45,
        fontsize=8
    )

ax.set_xlabel("Forecast horizon")
ax.set_ylabel("RMSE")
ax.set_title("Best backtested model at each horizon")
ax.grid(axis="y", alpha=.2)

fig.tight_layout()
fig.savefig(
    OUTDIR / "12_best_model_by_horizon.png",
    dpi=300,
    bbox_inches="tight"
)
fig.savefig(
    OUTDIR / "12_best_model_by_horizon.pdf",
    bbox_inches="tight"
)
plt.close(fig)


# ============================================================
# 12. FIGURE: EXAMPLE ITALY 2004-2030
# ============================================================

example_geo = "Italy"

hist_it = panel.loc[
    (panel["GEO"] == example_geo)
    & (panel[TARGET].notna()),
    ["YEAR", TARGET]
].copy()

fc_it = forecast.loc[
    forecast["GEO"] == example_geo
].copy()

if not hist_it.empty and not fc_it.empty:
    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(
        hist_it["YEAR"],
        hist_it[TARGET],
        marker="o",
        label="Observed"
    )

    ax.plot(
        fc_it["forecast_year"],
        fc_it["forecast_NEETRATE"],
        marker="o",
        linestyle="--",
        label="Forecast"
    )

    ax.fill_between(
        fc_it["forecast_year"],
        fc_it["lower_80"],
        fc_it["upper_80"],
        alpha=.2,
        label="Empirical 80% interval"
    )

    ax.axvline(
        LAST_OBS_YEAR,
        linestyle=":",
        linewidth=1
    )

    ax.set_xlabel("Year")
    ax.set_ylabel("NEETRATE")
    ax.set_title("SCOTT Forecast 2030 – Italy")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)

    fig.tight_layout()
    fig.savefig(
        OUTDIR / "12_italy_forecast_2030.png",
        dpi=300,
        bbox_inches="tight"
    )
    fig.savefig(
        OUTDIR / "12_italy_forecast_2030.pdf",
        bbox_inches="tight"
    )
    plt.close(fig)


# ============================================================
# 13. README
# ============================================================

readme = f"""
SCOTT FORECAST 2030
===================

PURPOSE
-------
Extend SCOTT from one-step prediction to defensible multi-horizon forecasting.

BACKTEST
--------
Forecast horizons:
    h = 1,...,{MAX_HORIZON}

Forecast origins:
    historical years beginning at {FIRST_ORIGIN_YEAR}

Models:
    Persistence
    Drift
    Linear trend full history
    Linear trend 5-year window
    Linear trend 8-year window

No future socioeconomic covariates are invented.

WHY NOT RECURSIVE XGBOOST?
--------------------------
The existing SCOTT XGBoost model uses contemporaneous structural covariates.
Those future covariates are unknown for 2024-2030.

Recursively forecasting NEETRATE while silently holding or fabricating future
GDP/UNEMP/INAC/etc. would mix assumptions with model evidence.

Therefore:
- XGBoost remains part of SCOTT Predict / Explain;
- SCOTT Forecast 2030 uses models that can be honestly backtested at horizons
  1-7 using only the observed NEETRATE history.

MODEL SELECTION
---------------
For each horizon h, the model with the lowest historical backtest RMSE is used
for the baseline 2024-2030 forecast.

UNCERTAINTY
-----------
The 80% interval is empirical:
historical signed forecast errors for the selected model/horizon are used to
construct a forecast band.

This is a forecasting uncertainty band, not a causal confidence interval.

OUTPUT
------
12_multihorizon_predictions.csv
12_metrics_by_horizon.csv
12_best_model_by_horizon.csv
12_error_profile_by_horizon.csv
12_SCOTT_FORECAST_2024_2030.csv
12_SCOTT_2030_COUNTRY_SUMMARY.csv

INTERPRETATION
--------------
A 2030 forecast should always be reported together with:
- forecast horizon;
- historically observed error at that horizon;
- uncertainty interval;
- explicit statement that it is a baseline projection, not a deterministic
  prediction of the future.
""".strip()

(OUTDIR / "12_README_FORECAST_2030.txt").write_text(
    readme,
    encoding="utf-8"
)


# ============================================================
# 14. CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("MULTI-HORIZON BACKTEST")
print("=" * 80)

print(
    metrics_by_h.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n" + "=" * 80)
print("BEST MODEL BY HORIZON")
print("=" * 80)

print(
    best_by_h[
        ["horizon", "model", "N", "MAE", "RMSE", "R2"]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n" + "=" * 80)
print("2030 FORECAST – TOP 10 HIGHEST")
print("=" * 80)

if not summary_2030.empty:
    print(
        summary_2030[
            [
                "GEO",
                "last_observed_NEETRATE",
                "forecast_NEETRATE",
                "lower_80",
                "upper_80",
                "change_vs_2023_pp",
                "selected_model",
            ]
        ].head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

print("\nOutput directory:")
print(OUTDIR)

