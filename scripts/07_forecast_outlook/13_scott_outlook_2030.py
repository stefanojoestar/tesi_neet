"""
13_scott_outlook_2030.py
========================
SCOTT Outlook 2030: short-term forecast + transparent long-term scenarios.

PURPOSE
-------
Keep a strict distinction between:

1. SHORT-TERM FORECAST
   2024 forecast based on the best validated h=1 model from module 12.

2. MEDIUM/LONG-TERM OUTLOOK
   2025-2030 scenario projections anchored to the 2024 forecast.

The scenarios are NOT probabilistic forecasts.
They are empirical what-if trajectories based on each country's historical
distribution of annual NEETRATE changes.

SCENARIOS
---------
For each country, historical annual changes are computed as:

    delta_t = NEETRATE_t - NEETRATE_{t-1}

Then:

- Improvement scenario:
      annual change = country 25th percentile of historical delta

- Baseline scenario:
      annual change = country median historical delta

- Adverse scenario:
      annual change = country 75th percentile of historical delta

If a country has too few valid annual changes, pooled European quantiles
are used as fallback.

IMPORTANT
---------
The labels "Improvement" and "Adverse" refer only to the direction of
NEETRATE change. They do not imply causal mechanisms.

INPUT
-----
Master_Panel_auto.xlsx
scott/forecast2030/12_SCOTT_FORECAST_2024_2030.csv
scott/forecast2030/12_best_model_by_horizon.csv
scott/forecast2030/12_error_profile_by_horizon.csv

OUTPUT
------
scott/outlook2030/
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 0. CONFIG
# ============================================================

ROOT = Path(__file__).resolve().parent
FORECAST_DIR = ROOT.parents[1] / "outputs" / "scott" / "forecast2030"
OUTDIR = ROOT.parents[1] / "outputs" / "scott" / "outlook2030"
OUTDIR.mkdir(parents=True, exist_ok=True)

MASTER_FILE = ROOT.parents[1] / "data" / "Master_Panel_TEST_VALIDATO.xlsx"

FORECAST_FILE = FORECAST_DIR / "12_SCOTT_FORECAST_2024_2030.csv"
BEST_FILE = FORECAST_DIR / "12_best_model_by_horizon.csv"
ERROR_FILE = FORECAST_DIR / "12_error_profile_by_horizon.csv"

for f in [FORECAST_FILE, BEST_FILE, ERROR_FILE]:
    if not f.exists():
        print(f"ERRORE: file non trovato: {f}")
        print("Esegui prima 12_scott_forecast_2030.py")
        sys.exit(1)

LAST_OBS_YEAR = 2023
SHORT_TERM_YEAR = 2024
OUTLOOK_YEARS = list(range(2025, 2031))
TARGET = "NEETRATE"

MIN_VALID_CHANGES = 8

# Conservative clipping for a rate expressed in percentage points.
LOWER_BOUND = 0.0
UPPER_BOUND = 100.0


# ============================================================
# 1. LOAD DATA
# ============================================================

panel = pd.read_excel(MASTER_FILE, sheet_name="Panel")
panel["YEAR"] = pd.to_numeric(panel["YEAR"], errors="coerce")
panel[TARGET] = pd.to_numeric(panel[TARGET], errors="coerce")
panel = panel.sort_values(["GEO", "YEAR"]).reset_index(drop=True)

fc = pd.read_csv(FORECAST_FILE, encoding="utf-8-sig")
best = pd.read_csv(BEST_FILE)
err = pd.read_csv(ERROR_FILE)

print("=" * 80)
print("SCOTT OUTLOOK 2030")
print("=" * 80)
print(f"Master panel: {MASTER_FILE.name}")
print(f"Countries: {panel['GEO'].nunique()}")
print(f"Observed period: {int(panel['YEAR'].min())}-{int(panel['YEAR'].max())}")


# ============================================================
# 2. HISTORICAL ANNUAL CHANGES
# ============================================================

change_rows = []

for geo, g in panel.groupby("GEO"):
    g = g.sort_values("YEAR").copy()

    g["prev_year"] = g["YEAR"].shift(1)
    g["prev_neet"] = g[TARGET].shift(1)

    g["delta"] = g[TARGET] - g["prev_neet"]

    valid = g.loc[
        g[TARGET].notna()
        & g["prev_neet"].notna()
        & (g["YEAR"] == g["prev_year"] + 1)
    ]

    for _, row in valid.iterrows():
        change_rows.append({
            "GEO": geo,
            "YEAR": int(row["YEAR"]),
            "delta_NEETRATE": float(row["delta"]),
        })

changes = pd.DataFrame(change_rows)

changes.to_csv(
    OUTDIR / "13_historical_annual_changes.csv",
    index=False,
    encoding="utf-8-sig"
)

# Pooled empirical quantiles for fallback.
pooled_q25 = changes["delta_NEETRATE"].quantile(0.25)
pooled_q50 = changes["delta_NEETRATE"].quantile(0.50)
pooled_q75 = changes["delta_NEETRATE"].quantile(0.75)


# ============================================================
# 3. COUNTRY SCENARIO PARAMETERS
# ============================================================

param_rows = []

for geo in sorted(panel["GEO"].dropna().unique()):
    vals = changes.loc[
        changes["GEO"] == geo,
        "delta_NEETRATE"
    ].dropna()

    use_fallback = len(vals) < MIN_VALID_CHANGES

    if use_fallback:
        q25, q50, q75 = pooled_q25, pooled_q50, pooled_q75
        source = "pooled_europe_fallback"
    else:
        q25 = vals.quantile(0.25)
        q50 = vals.quantile(0.50)
        q75 = vals.quantile(0.75)
        source = "country_empirical"

    # Enforce semantic ordering:
    # improvement <= baseline <= adverse.
    improvement = min(q25, q50, q75)
    baseline = np.median([q25, q50, q75])
    adverse = max(q25, q50, q75)

    param_rows.append({
        "GEO": geo,
        "n_valid_annual_changes": len(vals),
        "scenario_parameter_source": source,
        "improvement_annual_delta_pp": float(improvement),
        "baseline_annual_delta_pp": float(baseline),
        "adverse_annual_delta_pp": float(adverse),
    })

params = pd.DataFrame(param_rows)

params.to_csv(
    OUTDIR / "13_scenario_parameters.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 4. SHORT-TERM FORECAST 2024
# ============================================================

fc_2024 = fc.loc[
    fc["forecast_year"] == SHORT_TERM_YEAR
].copy()

if fc_2024.empty:
    raise RuntimeError("Forecast 2024 non trovato negli output del modulo 12.")

short_term = fc_2024[
    [
        "GEO",
        "last_observed_NEETRATE",
        "forecast_NEETRATE",
        "lower_80",
        "upper_80",
        "selected_model",
        "backtest_RMSE_at_h",
        "backtest_MAE_at_h",
    ]
].copy()

short_term = short_term.rename(columns={
    "forecast_NEETRATE": "forecast_2024",
    "lower_80": "forecast_2024_lower_80",
    "upper_80": "forecast_2024_upper_80",
    "selected_model": "forecast_2024_model",
    "backtest_RMSE_at_h": "forecast_2024_backtest_RMSE",
    "backtest_MAE_at_h": "forecast_2024_backtest_MAE",
})

short_term.to_csv(
    OUTDIR / "13_short_term_forecast_2024.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 5. BUILD SCENARIO TRAJECTORIES 2025-2030
# ============================================================

outlook_rows = []

merged = short_term.merge(
    params,
    on="GEO",
    how="left",
    validate="one_to_one"
)

for _, row in merged.iterrows():
    geo = row["GEO"]
    anchor = float(row["forecast_2024"])

    scenario_defs = {
        "Improvement": float(row["improvement_annual_delta_pp"]),
        "Baseline": float(row["baseline_annual_delta_pp"]),
        "Adverse": float(row["adverse_annual_delta_pp"]),
    }

    # Include 2023 observed and 2024 forecast as common anchors.
    outlook_rows.append({
        "GEO": geo,
        "YEAR": LAST_OBS_YEAR,
        "series_type": "Observed",
        "scenario": "Observed",
        "NEETRATE": float(row["last_observed_NEETRATE"]),
        "annual_delta_assumption_pp": np.nan,
        "is_forecast": False,
        "is_scenario": False,
    })

    outlook_rows.append({
        "GEO": geo,
        "YEAR": SHORT_TERM_YEAR,
        "series_type": "Short-term forecast",
        "scenario": "Validated forecast",
        "NEETRATE": anchor,
        "annual_delta_assumption_pp": np.nan,
        "is_forecast": True,
        "is_scenario": False,
    })

    for scenario_name, annual_delta in scenario_defs.items():
        for year in OUTLOOK_YEARS:
            steps = year - SHORT_TERM_YEAR
            value = anchor + steps * annual_delta
            value = float(np.clip(value, LOWER_BOUND, UPPER_BOUND))

            outlook_rows.append({
                "GEO": geo,
                "YEAR": year,
                "series_type": "Scenario outlook",
                "scenario": scenario_name,
                "NEETRATE": value,
                "annual_delta_assumption_pp": annual_delta,
                "is_forecast": False,
                "is_scenario": True,
            })

outlook = pd.DataFrame(outlook_rows)

outlook.to_csv(
    OUTDIR / "13_SCOTT_OUTLOOK_2023_2030.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 6. ADD EMPIRICAL UNCERTAINTY ENVELOPE TO BASELINE
# ============================================================

# The baseline scenario is not probabilistic, but we can juxtapose it with
# the historically observed forecast error envelope by horizon.
baseline = outlook.loc[
    (outlook["scenario"] == "Baseline")
    | (outlook["scenario"] == "Validated forecast")
    | (outlook["scenario"] == "Observed")
].copy()

baseline["horizon_from_2023"] = baseline["YEAR"] - LAST_OBS_YEAR

baseline["uncertainty_lower_80"] = np.nan
baseline["uncertainty_upper_80"] = np.nan

for idx, row in baseline.iterrows():
    h = int(row["horizon_from_2023"])

    if h == 0:
        baseline.loc[idx, "uncertainty_lower_80"] = row["NEETRATE"]
        baseline.loc[idx, "uncertainty_upper_80"] = row["NEETRATE"]
        continue

    er = err.loc[err["horizon"] == h]

    if er.empty:
        continue

    e = er.iloc[0]

    # Historical signed error = prediction - observed
    lower = row["NEETRATE"] - float(e["error_q90"])
    upper = row["NEETRATE"] - float(e["error_q10"])

    baseline.loc[idx, "uncertainty_lower_80"] = float(
        np.clip(min(lower, upper), LOWER_BOUND, UPPER_BOUND)
    )
    baseline.loc[idx, "uncertainty_upper_80"] = float(
        np.clip(max(lower, upper), LOWER_BOUND, UPPER_BOUND)
    )

baseline.to_csv(
    OUTDIR / "13_baseline_with_uncertainty.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 7. 2030 SUMMARY
# ============================================================

summary = (
    outlook.loc[
        (outlook["YEAR"] == 2030)
        & (outlook["is_scenario"])
    ]
    .pivot(
        index="GEO",
        columns="scenario",
        values="NEETRATE"
    )
    .reset_index()
)

summary = summary.merge(
    short_term[
        ["GEO", "last_observed_NEETRATE", "forecast_2024"]
    ],
    on="GEO",
    how="left"
)

summary["Baseline_change_vs_2023_pp"] = (
    summary["Baseline"]
    - summary["last_observed_NEETRATE"]
)

summary = summary.sort_values(
    "Baseline",
    ascending=False
)

summary.to_csv(
    OUTDIR / "13_SCOTT_2030_SCENARIO_SUMMARY.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 8. DASHBOARD-READY OUTPUT
# ============================================================

dashboard = outlook.merge(
    params,
    on="GEO",
    how="left"
)

dashboard.to_csv(
    OUTDIR / "13_SCOTT_OUTLOOK_TABLEAU_STREAMLIT.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 9. FIGURE: ITALY OUTLOOK
# ============================================================

example_geo = "Italy"

hist_it = panel.loc[
    (panel["GEO"] == example_geo)
    & (panel[TARGET].notna()),
    ["YEAR", TARGET]
].copy()

out_it = outlook.loc[
    outlook["GEO"] == example_geo
].copy()

base_it = baseline.loc[
    baseline["GEO"] == example_geo
].sort_values("YEAR")

if not hist_it.empty and not out_it.empty:
    fig, ax = plt.subplots(figsize=(11, 6))

    # Historical observations
    ax.plot(
        hist_it["YEAR"],
        hist_it[TARGET],
        marker="o",
        label="Observed"
    )

    # Scenario lines
    for scenario in ["Improvement", "Baseline", "Adverse"]:
        g = out_it.loc[
            out_it["scenario"] == scenario
        ].sort_values("YEAR")

        # prepend 2024 anchor
        anchor_row = out_it.loc[
            out_it["scenario"] == "Validated forecast"
        ]

        if not anchor_row.empty:
            x = [2024] + g["YEAR"].tolist()
            y = [float(anchor_row["NEETRATE"].iloc[0])] + g["NEETRATE"].tolist()
        else:
            x = g["YEAR"].tolist()
            y = g["NEETRATE"].tolist()

        ax.plot(
            x,
            y,
            marker="o",
            linestyle="--",
            label=scenario
        )

    # Historical error envelope around baseline scenario.
    valid_band = base_it.dropna(
        subset=["uncertainty_lower_80", "uncertainty_upper_80"]
    )

    if not valid_band.empty:
        ax.fill_between(
            valid_band["YEAR"],
            valid_band["uncertainty_lower_80"],
            valid_band["uncertainty_upper_80"],
            alpha=.15,
            label="Historical 80% error envelope"
        )

    ax.axvline(2023, linestyle=":", linewidth=1)

    ax.set_xlabel("Year")
    ax.set_ylabel("NEETRATE")
    ax.set_title("SCOTT Outlook 2030 – Italy")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)

    fig.tight_layout()
    fig.savefig(
        OUTDIR / "13_italy_outlook_2030.png",
        dpi=300,
        bbox_inches="tight"
    )
    fig.savefig(
        OUTDIR / "13_italy_outlook_2030.pdf",
        bbox_inches="tight"
    )
    plt.close(fig)


# ============================================================
# 10. README
# ============================================================

readme = """
SCOTT OUTLOOK 2030
==================

ARCHITECTURE
------------
Observed data:
    through 2023

Validated short-term forecast:
    2024

Scenario outlook:
    2025-2030

The 2025-2030 trajectories are NOT point forecasts.

SCENARIO CONSTRUCTION
---------------------
Each country's historical consecutive annual NEETRATE changes are used.

Improvement:
    25th percentile of historical annual change

Baseline:
    median historical annual change

Adverse:
    75th percentile of historical annual change

If fewer than 8 valid annual changes are available, pooled European
quantiles are used.

WHY
---
Module 12 demonstrated that persistence is the best backtested model at
every horizon h=1,...,7, but a pure persistence forecast is flat and becomes
progressively uncertain.

Rather than fabricate future socioeconomic covariates for XGBoost, this
module separates:

    forecast      = validated short-term statistical prediction
    outlook       = transparent long-term what-if trajectories

UNCERTAINTY
-----------
The historical 80% error envelope comes from module 12's empirical signed
forecast errors by horizon.

It is displayed around the baseline outlook for context.

It should NOT be interpreted as a causal confidence interval or as a formal
probability distribution over the three scenarios.

DASHBOARD
---------
Recommended presentation:

Forecast:
    2024 point forecast + historical error interval

Outlook 2030:
    Improvement / Baseline / Adverse scenario selector

Historical validation:
    multi-horizon RMSE degradation from module 12
""".strip()

(OUTDIR / "13_README_SCOTT_OUTLOOK.txt").write_text(
    readme,
    encoding="utf-8"
)


# ============================================================
# 11. CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("EMPIRICAL SCENARIO PARAMETERS – POOLED FALLBACK")
print("=" * 80)
print(f"European q25 annual ΔNEET: {pooled_q25:.3f} p.p.")
print(f"European median annual ΔNEET: {pooled_q50:.3f} p.p.")
print(f"European q75 annual ΔNEET: {pooled_q75:.3f} p.p.")

print("\n" + "=" * 80)
print("ITALY SCENARIO PARAMETERS")
print("=" * 80)

it_params = params.loc[params["GEO"] == "Italy"]

if not it_params.empty:
    print(
        it_params.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}"
        )
    )

print("\n" + "=" * 80)
print("2030 SCENARIO SUMMARY – TOP 10 BASELINE")
print("=" * 80)

print(
    summary[
        [
            "GEO",
            "last_observed_NEETRATE",
            "forecast_2024",
            "Improvement",
            "Baseline",
            "Adverse",
            "Baseline_change_vs_2023_pp",
        ]
    ].head(10).to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

print("\nOutput directory:")
print(OUTDIR)

