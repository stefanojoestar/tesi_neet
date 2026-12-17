"""
05_eiri_validation.py
=====================
Validazione empirica e robustness dell'EIRI.

OBIETTIVO
---------
Validare l'EIRI senza utilizzare NEETRATE nella sua costruzione.

Il modulo esegue:
1. validità convergente EIRI ↔ NEETRATE;
2. regressioni pooled e panel two-way fixed effects;
3. relazione dei singoli pilastri con NEETRATE;
4. leave-one-pillar-out sensitivity;
5. stabilità dei ranking;
6. confronto EIRI-Core vs EIRI-Extended;
7. confronto temporale:
      Pre-Covid: 2007-2019
      Covid / transizione: 2020-2021
      Post-invasione: 2022-2023
8. grafici e tabelle per la tesi.

IMPORTANTE
----------
Le regressioni di validazione misurano associazione/convergent validity.
NON identificano effetti causali.

INPUT ATTESI
------------
Cartella:
    eiri_outputs/

File:
    EIRI_ANALYTIC_DATASET.csv
    EIRI_CORE_2007_2023.csv
    EIRI_EXTENDED_2011_2023.csv

OUTPUT
------
Cartella:
    eiri_validation/
"""

from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import statsmodels.formula.api as smf
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False


# ============================================================
# 0. CONFIGURAZIONE
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_DIR = SCRIPT_DIR.parents[1] / "outputs" / "eiri" / "04_eiri_build" / "eiri_outputs"
OUTDIR = SCRIPT_DIR.parents[1] / "outputs" / "eiri" / "05_eiri_validation" / "eiri_validation"
OUTDIR.mkdir(exist_ok=True)

ANALYTIC_FILE = INPUT_DIR / "EIRI_ANALYTIC_DATASET.csv"
CORE_FILE = INPUT_DIR / "EIRI_CORE_2007_2023.csv"
EXT_FILE = INPUT_DIR / "EIRI_EXTENDED_2011_2023.csv"

PILLARS = [
    "LABOUR_Z",
    "EDUCATION_Z",
    "MATERIAL_Z",
    "SOCIAL_Z",
]

PILLAR_LABELS = {
    "LABOUR_Z": "Labour-market exclusion",
    "EDUCATION_Z": "Education & human capital",
    "MATERIAL_Z": "Material deprivation & inequality",
    "SOCIAL_Z": "Social protection & opportunities",
}

PERIODS = {
    "Pre-Covid": (2007, 2019),
    "Covid / transition": (2020, 2021),
    "Post-invasion": (2022, 2023),
}


# ============================================================
# 1. HELPERS
# ============================================================

def save_figure(fig, filename):
    png = OUTDIR / f"{filename}.png"
    pdf = OUTDIR / f"{filename}.pdf"

    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")

    print(f"Saved: {png}")
    print(f"Saved: {pdf}")


def add_period(df):
    out = df.copy()

    def classify(year):
        if 2007 <= year <= 2019:
            return "Pre-Covid"
        if 2020 <= year <= 2021:
            return "Covid / transition"
        if 2022 <= year <= 2023:
            return "Post-invasion"
        return np.nan

    out["PERIOD"] = out["YEAR"].apply(classify)
    return out


def safe_corr(df, x, y, method="pearson"):
    sub = df[[x, y]].dropna()

    if len(sub) < 3:
        return np.nan, len(sub)

    return sub[x].corr(sub[y], method=method), len(sub)


def rank_series(series):
    # rank 1 = maggiore vulnerabilità
    return series.rank(method="average", ascending=False)


# ============================================================
# 2. LOAD DATA
# ============================================================

for f in [ANALYTIC_FILE, CORE_FILE, EXT_FILE]:
    if not f.exists():
        print(f"ERRORE: file non trovato: {f}")
        print("Esegui prima 04_eiri_build.py.")
        sys.exit(1)

analytic = pd.read_csv(ANALYTIC_FILE, encoding="utf-8-sig")
core = pd.read_csv(CORE_FILE, encoding="utf-8-sig")
extended = pd.read_csv(EXT_FILE, encoding="utf-8-sig")

for d in [analytic, core, extended]:
    d["YEAR"] = pd.to_numeric(d["YEAR"], errors="coerce")

if "NEETRATE" not in analytic.columns:
    raise KeyError(
        "NEETRATE non presente in EIRI_ANALYTIC_DATASET.csv. "
        "La validazione esterna richiede NEETRATE."
    )

analytic = add_period(analytic)
core = add_period(core)
extended = add_period(extended)

print("=" * 76)
print("EIRI VALIDATION")
print("=" * 76)
print(f"Analytic dataset: {analytic.shape}")
print(f"Valid EIRI-Core: {analytic['EIRI_Z'].notna().sum()}")
print(f"Valid NEETRATE: {analytic['NEETRATE'].notna().sum()}")


# ============================================================
# 3. VALIDITÀ CONVERGENTE: EIRI ↔ NEETRATE
# ============================================================

pearson, n_p = safe_corr(
    analytic,
    "EIRI_Z",
    "NEETRATE",
    "pearson"
)

spearman, n_s = safe_corr(
    analytic,
    "EIRI_Z",
    "NEETRATE",
    "spearman"
)

corr_summary = pd.DataFrame({
    "comparison": ["EIRI_Z vs NEETRATE"],
    "N": [min(n_p, n_s)],
    "pearson": [pearson],
    "spearman": [spearman],
})

corr_summary.to_csv(
    OUTDIR / "01_eiri_neetrate_correlations.csv",
    index=False
)

print("\n" + "=" * 76)
print("CONVERGENT VALIDITY: EIRI ↔ NEETRATE")
print("=" * 76)
print(corr_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


# ============================================================
# 4. CORRELAZIONI PER PERIODO
# ============================================================

period_corr_rows = []

for period, (start, end) in PERIODS.items():
    sub = analytic[
        analytic["YEAR"].between(start, end)
    ].copy()

    p, n1 = safe_corr(sub, "EIRI_Z", "NEETRATE", "pearson")
    s, n2 = safe_corr(sub, "EIRI_Z", "NEETRATE", "spearman")

    period_corr_rows.append({
        "period": period,
        "start_year": start,
        "end_year": end,
        "N": min(n1, n2),
        "pearson": p,
        "spearman": s,
    })

period_corr = pd.DataFrame(period_corr_rows)

period_corr.to_csv(
    OUTDIR / "02_eiri_neetrate_correlations_by_period.csv",
    index=False
)


# ============================================================
# 5. PILLAR ↔ NEETRATE
# ============================================================

pillar_rows = []

for pillar in PILLARS:
    p, n1 = safe_corr(
        analytic,
        pillar,
        "NEETRATE",
        "pearson"
    )

    s, n2 = safe_corr(
        analytic,
        pillar,
        "NEETRATE",
        "spearman"
    )

    pillar_rows.append({
        "pillar": pillar,
        "pillar_label": PILLAR_LABELS[pillar],
        "N": min(n1, n2),
        "pearson": p,
        "spearman": s,
    })

pillar_corr = pd.DataFrame(pillar_rows)

pillar_corr.to_csv(
    OUTDIR / "03_pillar_neetrate_correlations.csv",
    index=False
)


# ============================================================
# 6. REGRESSIONI DI VALIDAZIONE
# ============================================================

regression_rows = []

if STATSMODELS_AVAILABLE:
    regdata = analytic[
        ["GEO", "YEAR", "NEETRATE", "EIRI_Z"]
    ].dropna().copy()

    # --------------------------------------------------------
    # 6A. Pooled OLS
    # --------------------------------------------------------
    pooled = smf.ols(
        "NEETRATE ~ EIRI_Z",
        data=regdata
    ).fit(cov_type="HC1")

    regression_rows.append({
        "model": "Pooled OLS HC1",
        "N": int(pooled.nobs),
        "beta_EIRI": pooled.params.get("EIRI_Z", np.nan),
        "se_EIRI": pooled.bse.get("EIRI_Z", np.nan),
        "p_EIRI": pooled.pvalues.get("EIRI_Z", np.nan),
        "ci_low": pooled.conf_int().loc["EIRI_Z", 0],
        "ci_high": pooled.conf_int().loc["EIRI_Z", 1],
        "R2": pooled.rsquared,
        "FE_country": False,
        "FE_year": False,
    })

    # --------------------------------------------------------
    # 6B. Country FE
    # --------------------------------------------------------
    country_fe = smf.ols(
        "NEETRATE ~ EIRI_Z + C(GEO)",
        data=regdata
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": regdata["GEO"]}
    )

    regression_rows.append({
        "model": "Country FE, clustered GEO",
        "N": int(country_fe.nobs),
        "beta_EIRI": country_fe.params.get("EIRI_Z", np.nan),
        "se_EIRI": country_fe.bse.get("EIRI_Z", np.nan),
        "p_EIRI": country_fe.pvalues.get("EIRI_Z", np.nan),
        "ci_low": country_fe.conf_int().loc["EIRI_Z", 0],
        "ci_high": country_fe.conf_int().loc["EIRI_Z", 1],
        "R2": country_fe.rsquared,
        "FE_country": True,
        "FE_year": False,
    })

    # --------------------------------------------------------
    # 6C. Two-way FE
    # --------------------------------------------------------
    twfe = smf.ols(
        "NEETRATE ~ EIRI_Z + C(GEO) + C(YEAR)",
        data=regdata
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": regdata["GEO"]}
    )

    regression_rows.append({
        "model": "Country + Year FE, clustered GEO",
        "N": int(twfe.nobs),
        "beta_EIRI": twfe.params.get("EIRI_Z", np.nan),
        "se_EIRI": twfe.bse.get("EIRI_Z", np.nan),
        "p_EIRI": twfe.pvalues.get("EIRI_Z", np.nan),
        "ci_low": twfe.conf_int().loc["EIRI_Z", 0],
        "ci_high": twfe.conf_int().loc["EIRI_Z", 1],
        "R2": twfe.rsquared,
        "FE_country": True,
        "FE_year": True,
    })

else:
    print(
        "\nATTENZIONE: statsmodels non installato. "
        "Le regressioni non verranno eseguite."
    )
    print("Installazione: py -m pip install statsmodels")

regression_results = pd.DataFrame(regression_rows)

regression_results.to_csv(
    OUTDIR / "04_validation_regressions.csv",
    index=False
)

if not regression_results.empty:
    print("\n" + "=" * 76)
    print("VALIDATION REGRESSIONS")
    print("=" * 76)
    print(
        regression_results.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )


# ============================================================
# 7. LEAVE-ONE-PILLAR-OUT SENSITIVITY
# ============================================================

loo = analytic[
    ["GEO", "YEAR", "EIRI_Z", "NEETRATE"] + PILLARS
].copy()

loo_rows = []

for removed in PILLARS:
    included = [p for p in PILLARS if p != removed]

    colname = f"EIRI_MINUS_{removed.replace('_Z', '')}"
    loo[colname] = loo[included].mean(axis=1)

    # Il confronto viene fatto dove entrambi gli score esistono.
    sub = loo[["EIRI_Z", colname, "NEETRATE"]].dropna()

    pearson_with_full = sub["EIRI_Z"].corr(
        sub[colname],
        method="pearson"
    )

    spearman_with_full = sub["EIRI_Z"].corr(
        sub[colname],
        method="spearman"
    )

    pearson_neet = sub[colname].corr(
        sub["NEETRATE"],
        method="pearson"
    )

    spearman_neet = sub[colname].corr(
        sub["NEETRATE"],
        method="spearman"
    )

    loo_rows.append({
        "removed_pillar": removed,
        "removed_label": PILLAR_LABELS[removed],
        "N": len(sub),
        "corr_with_full_EIRI_pearson": pearson_with_full,
        "corr_with_full_EIRI_spearman": spearman_with_full,
        "corr_with_NEETRATE_pearson": pearson_neet,
        "corr_with_NEETRATE_spearman": spearman_neet,
    })

loo_summary = pd.DataFrame(loo_rows)

loo_summary.to_csv(
    OUTDIR / "05_leave_one_pillar_out.csv",
    index=False
)

loo.to_csv(
    OUTDIR / "06_leave_one_pillar_out_scores.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 8. RANK STABILITY: FULL EIRI vs LEAVE-ONE-OUT
# ============================================================

rank_rows = []

for removed in PILLARS:
    score_col = f"EIRI_MINUS_{removed.replace('_Z', '')}"

    for year, g in loo.groupby("YEAR"):
        sub = g[["EIRI_Z", score_col]].dropna()

        if len(sub) < 3:
            continue

        r_full = rank_series(sub["EIRI_Z"])
        r_alt = rank_series(sub[score_col])

        rho = r_full.corr(r_alt, method="spearman")

        rank_rows.append({
            "YEAR": int(year),
            "removed_pillar": removed,
            "N": len(sub),
            "spearman_rank_correlation": rho,
        })

rank_stability = pd.DataFrame(rank_rows)

rank_stability.to_csv(
    OUTDIR / "07_rank_stability_leave_one_out.csv",
    index=False
)

rank_summary = (
    rank_stability
    .groupby("removed_pillar")
    .agg(
        years=("YEAR", "nunique"),
        mean_rank_rho=("spearman_rank_correlation", "mean"),
        min_rank_rho=("spearman_rank_correlation", "min"),
        max_rank_rho=("spearman_rank_correlation", "max"),
    )
    .reset_index()
)

rank_summary.to_csv(
    OUTDIR / "08_rank_stability_summary.csv",
    index=False
)


# ============================================================
# 9. EIRI-CORE vs EIRI-EXTENDED
# ============================================================

ext_cols = [
    "GEO",
    "YEAR",
    "EIRI_EXT_Z",
    "EIRI_EXT_0_100",
    "DISTRESS_Z",
]

ext_available = [
    c for c in ext_cols
    if c in extended.columns
]

core_ext = analytic.merge(
    extended[ext_available],
    on=["GEO", "YEAR"],
    how="inner"
)

core_ext_valid = core_ext[
    ["EIRI_Z", "EIRI_EXT_Z"]
].dropna()

if len(core_ext_valid) > 2:
    core_ext_pearson = core_ext_valid["EIRI_Z"].corr(
        core_ext_valid["EIRI_EXT_Z"],
        method="pearson"
    )

    core_ext_spearman = core_ext_valid["EIRI_Z"].corr(
        core_ext_valid["EIRI_EXT_Z"],
        method="spearman"
    )
else:
    core_ext_pearson = np.nan
    core_ext_spearman = np.nan

core_ext_summary = pd.DataFrame({
    "comparison": ["EIRI-Core vs EIRI-Extended"],
    "N": [len(core_ext_valid)],
    "pearson": [core_ext_pearson],
    "spearman": [core_ext_spearman],
})

core_ext_summary.to_csv(
    OUTDIR / "09_core_vs_extended.csv",
    index=False
)


# ============================================================
# 10. RANK STABILITY CORE vs EXTENDED
# ============================================================

core_ext_rank_rows = []

for year, g in core_ext.groupby("YEAR"):
    sub = g[
        ["EIRI_Z", "EIRI_EXT_Z"]
    ].dropna()

    if len(sub) < 3:
        continue

    core_rank = rank_series(sub["EIRI_Z"])
    ext_rank = rank_series(sub["EIRI_EXT_Z"])

    core_ext_rank_rows.append({
        "YEAR": int(year),
        "N": len(sub),
        "spearman_rank_correlation":
            core_rank.corr(ext_rank, method="spearman"),
    })

core_ext_rank = pd.DataFrame(core_ext_rank_rows)

core_ext_rank.to_csv(
    OUTDIR / "10_core_extended_rank_stability.csv",
    index=False
)


# ============================================================
# 11. TEMPORAL DESCRIPTIVE VALIDATION
# ============================================================

temporal_rows = []

for period, (start, end) in PERIODS.items():
    sub = analytic[
        analytic["YEAR"].between(start, end)
    ].copy()

    valid = sub[
        ["EIRI_Z", "EIRI_0_100", "NEETRATE"]
    ].dropna()

    temporal_rows.append({
        "period": period,
        "start_year": start,
        "end_year": end,
        "N": len(valid),
        "countries": sub["GEO"].nunique(),
        "mean_EIRI_Z": valid["EIRI_Z"].mean(),
        "median_EIRI_Z": valid["EIRI_Z"].median(),
        "mean_EIRI_0_100": valid["EIRI_0_100"].mean(),
        "mean_NEETRATE": valid["NEETRATE"].mean(),
        "sd_EIRI_Z": valid["EIRI_Z"].std(),
        "sd_NEETRATE": valid["NEETRATE"].std(),
    })

temporal_summary = pd.DataFrame(temporal_rows)

temporal_summary.to_csv(
    OUTDIR / "11_temporal_validation_summary.csv",
    index=False
)


# ============================================================
# 12. YEARLY RANKINGS
# ============================================================

rankings = analytic[
    [
        "GEO",
        "YEAR",
        "EIRI_Z",
        "EIRI_0_100",
        "EIRI_RANK_YEAR",
        "NEETRATE",
        "PERIOD",
    ]
].copy()

rankings.to_csv(
    OUTDIR / "12_eiri_yearly_rankings.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 13. TOP/BOTTOM COUNTRIES BY YEAR
# ============================================================

top_bottom_rows = []

for year, g in rankings.groupby("YEAR"):
    valid = g.dropna(subset=["EIRI_0_100"]).sort_values(
        "EIRI_0_100",
        ascending=False
    )

    if valid.empty:
        continue

    top = valid.head(5)
    bottom = valid.tail(5).sort_values("EIRI_0_100")

    for _, row in top.iterrows():
        top_bottom_rows.append({
            "YEAR": int(year),
            "group": "Highest vulnerability",
            "GEO": row["GEO"],
            "EIRI_0_100": row["EIRI_0_100"],
            "NEETRATE": row["NEETRATE"],
        })

    for _, row in bottom.iterrows():
        top_bottom_rows.append({
            "YEAR": int(year),
            "group": "Lowest vulnerability",
            "GEO": row["GEO"],
            "EIRI_0_100": row["EIRI_0_100"],
            "NEETRATE": row["NEETRATE"],
        })

top_bottom = pd.DataFrame(top_bottom_rows)

top_bottom.to_csv(
    OUTDIR / "13_top_bottom_countries_by_year.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 14. GRAPH: EIRI vs NEETRATE
# ============================================================

scatter = analytic[
    ["EIRI_Z", "NEETRATE"]
].dropna()

fig, ax = plt.subplots(figsize=(7.5, 6))

ax.scatter(
    scatter["EIRI_Z"],
    scatter["NEETRATE"],
    alpha=.55,
    s=24
)

if len(scatter) >= 2:
    coef = np.polyfit(
        scatter["EIRI_Z"],
        scatter["NEETRATE"],
        1
    )

    xline = np.linspace(
        scatter["EIRI_Z"].min(),
        scatter["EIRI_Z"].max(),
        200
    )

    yline = coef[0] * xline + coef[1]

    ax.plot(
        xline,
        yline,
        linewidth=1.5
    )

ax.set_xlabel("EIRI (standardized score)")
ax.set_ylabel("NEET rate")
ax.set_title(
    f"EIRI-Core and NEET rate\n"
    f"Pearson r = {pearson:.3f}"
)

ax.grid(alpha=.2)

fig.tight_layout()
save_figure(fig, "14_eiri_vs_neetrate")
plt.close(fig)


# ============================================================
# 15. GRAPH: CORRELATIONS BY PERIOD
# ============================================================

fig, ax = plt.subplots(figsize=(8.5, 5.5))

x = np.arange(len(period_corr))

ax.plot(
    x,
    period_corr["pearson"],
    marker="o",
    label="Pearson"
)

ax.plot(
    x,
    period_corr["spearman"],
    marker="o",
    label="Spearman"
)

ax.axhline(0, linewidth=.8)

ax.set_xticks(x)
ax.set_xticklabels(period_corr["period"])
ax.set_ylabel("Correlation with NEETRATE")
ax.set_title("EIRI-Core validity across historical periods")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=.2)

fig.tight_layout()
save_figure(fig, "15_eiri_neet_correlation_by_period")
plt.close(fig)


# ============================================================
# 16. GRAPH: PILLAR VALIDITY
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5.5))

order = pillar_corr.sort_values(
    "pearson"
)

ax.barh(
    order["pillar_label"],
    order["pearson"]
)

ax.axvline(0, linewidth=.8)
ax.set_xlabel("Pearson correlation with NEETRATE")
ax.set_title("Convergent validity of EIRI pillars")
ax.grid(axis="x", alpha=.2)

fig.tight_layout()
save_figure(fig, "16_pillar_neetrate_correlations")
plt.close(fig)


# ============================================================
# 17. GRAPH: LEAVE-ONE-PILLAR-OUT
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5.5))

plot_loo = loo_summary.copy()
plot_loo["label"] = plot_loo["removed_label"]

ax.barh(
    plot_loo["label"],
    plot_loo["corr_with_full_EIRI_spearman"]
)

ax.set_xlim(0, 1)
ax.set_xlabel("Spearman correlation with full EIRI")
ax.set_title("EIRI sensitivity – leave-one-pillar-out")
ax.grid(axis="x", alpha=.2)

fig.tight_layout()
save_figure(fig, "17_leave_one_pillar_out_stability")
plt.close(fig)


# ============================================================
# 18. GRAPH: TEMPORAL MEANS
# ============================================================

fig, ax = plt.subplots(figsize=(8.5, 5.5))

x = np.arange(len(temporal_summary))

ax.plot(
    x,
    temporal_summary["mean_EIRI_0_100"],
    marker="o"
)

ax.set_xticks(x)
ax.set_xticklabels(temporal_summary["period"])
ax.set_ylabel("Mean EIRI (0-100)")
ax.set_title("Mean EIRI across historical periods")
ax.grid(axis="y", alpha=.2)

fig.tight_layout()
save_figure(fig, "18_mean_eiri_by_period")
plt.close(fig)


# ============================================================
# 19. TESTO METODOLOGICO / README
# ============================================================

readme = """
EIRI VALIDATION – METHODOLOGICAL NOTES
======================================

1. CONVERGENT VALIDITY
EIRI is compared with NEETRATE, which was deliberately excluded from
the index construction. A positive association is expected if EIRI
captures dimensions related to youth vulnerability.

2. REGRESSIONS
Pooled OLS, country fixed effects, and two-way country/year fixed effects
are estimated. These models are validation exercises and must not be
interpreted as causal estimates.

3. PILLAR VALIDITY
Each conceptual pillar is separately compared with NEETRATE to evaluate
which dimensions are most closely associated with the external outcome.

4. LEAVE-ONE-PILLAR-OUT
The index is reconstructed after excluding one pillar at a time.
High correlation with the full EIRI indicates that the overall index is
not driven exclusively by a single conceptual dimension.

5. RANK STABILITY
Annual country rankings are compared under alternative specifications.

6. CORE vs EXTENDED
EIRI-Core is compared with EIRI-Extended over their common support.
The Extended specification adds the Health & Social Distress pillar
(CRIME and SUICIDE).

7. TEMPORAL SUBPERIODS
Pre-Covid:          2007-2019
Covid / transition: 2020-2021
Post-invasion:      2022-2023

The labels identify historical periods and do not imply causal attribution
of changes to Covid-19 or the Russian invasion of Ukraine.

8. NEXT STEP
After validation and robustness checks are accepted, EIRI can be treated
as a validated analytical feature and passed downstream to:
- econometric analysis;
- forecasting / machine learning;
- SCOTT.
""".strip()

(OUTDIR / "19_README_VALIDATION.txt").write_text(
    readme,
    encoding="utf-8"
)


# ============================================================
# 20. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 76)
print("VALIDATION SUMMARY")
print("=" * 76)

print("\nEIRI ↔ NEETRATE:")
print(f"  N        = {min(n_p, n_s)}")
print(f"  Pearson  = {pearson:.6f}")
print(f"  Spearman = {spearman:.6f}")

print("\nBy period:")
print(
    period_corr.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nPillar correlations:")
print(
    pillar_corr[
        ["pillar_label", "N", "pearson", "spearman"]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nLeave-one-pillar-out:")
print(
    loo_summary[
        [
            "removed_label",
            "N",
            "corr_with_full_EIRI_pearson",
            "corr_with_full_EIRI_spearman",
            "corr_with_NEETRATE_pearson",
            "corr_with_NEETRATE_spearman",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nCore vs Extended:")
print(
    core_ext_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nOutput directory:")
print(OUTDIR)

if not STATSMODELS_AVAILABLE:
    print(
        "\nPer eseguire anche le regressioni:\n"
        "    py -m pip install statsmodels"
    )

print("\nDone.")
