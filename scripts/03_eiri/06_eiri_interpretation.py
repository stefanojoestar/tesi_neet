"""
06_eiri_interpretation.py
=========================
Interpretazione sostantiva dell'EIRI dopo la validazione.

OBIETTIVO
---------
Questo modulo non modifica la specifica EIRI v1.0.
Serve a capire quale storia empirica racconta l'indice in Europa.

Analisi incluse
---------------
1. ranking selezionati: 2007, 2019, 2021, 2023;
2. variazioni di ranking tra anni chiave;
3. variazioni EIRI tra anni chiave;
4. contributo dei quattro pilastri;
5. distribuzione EIRI;
6. confronto tra periodi storici:
      Pre-Covid: 2007-2019
      Covid / transition: 2020-2021
      Post-invasion: 2022-2023
7. outlier country-year;
8. confronto ranking Core vs Extended;
9. heatmap paese x anno;
10. profili paese (EIRI + pilastri) negli anni chiave;
11. export di tabelle per tesi/Tableau.

IMPORTANTE
----------
Questa è un'analisi descrittiva/interpretativa.
Non attribuisce causalmente variazioni a Covid-19 o guerra.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 0. CONFIGURAZIONE
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_DIR = SCRIPT_DIR.parents[1] / "outputs" / "eiri" / "04_eiri_build" / "eiri_outputs"
OUTDIR = SCRIPT_DIR.parents[1] / "outputs" / "eiri" / "06_eiri_interpretation" / "eiri_interpretation"
OUTDIR.mkdir(exist_ok=True)

CORE_FILE = INPUT_DIR / "EIRI_CORE_2007_2023.csv"
EXT_FILE = INPUT_DIR / "EIRI_EXTENDED_2011_2023.csv"

KEY_YEARS = [2007, 2019, 2021, 2023]

PILLARS = [
    "LABOUR_Z",
    "EDUCATION_Z",
    "MATERIAL_Z",
    "SOCIAL_Z",
]

PILLAR_LABELS = {
    "LABOUR_Z": "Labour",
    "EDUCATION_Z": "Education",
    "MATERIAL_Z": "Material",
    "SOCIAL_Z": "Social",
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


def annual_rank(df):
    out = df.copy()
    out["RANK_YEAR"] = (
        out.groupby("YEAR")["EIRI_0_100"]
           .rank(method="min", ascending=False)
    )
    return out


# ============================================================
# 2. LOAD DATA
# ============================================================

for f in [CORE_FILE, EXT_FILE]:
    if not f.exists():
        print(f"ERRORE: file non trovato: {f}")
        print("Esegui prima 04_eiri_build.py.")
        sys.exit(1)

core = pd.read_csv(CORE_FILE, encoding="utf-8-sig")
extended = pd.read_csv(EXT_FILE, encoding="utf-8-sig")

core["YEAR"] = pd.to_numeric(core["YEAR"], errors="coerce")
extended["YEAR"] = pd.to_numeric(extended["YEAR"], errors="coerce")

core = add_period(core)
extended = add_period(extended)
core = annual_rank(core)

print("=" * 76)
print("EIRI INTERPRETATION")
print("=" * 76)
print(f"Core observations: {len(core)}")
print(f"Valid EIRI-Core: {core['EIRI_Z'].notna().sum()}")
print(f"Countries: {core['GEO'].nunique()}")


# ============================================================
# 3. RANKINGS FOR KEY YEARS
# ============================================================

ranking_rows = []

for year in KEY_YEARS:
    sub = core.loc[
        core["YEAR"] == year,
        ["GEO", "YEAR", "EIRI_Z", "EIRI_0_100", "RANK_YEAR"] + PILLARS
    ].dropna(subset=["EIRI_0_100"]).copy()

    sub = sub.sort_values("EIRI_0_100", ascending=False)

    for _, row in sub.iterrows():
        ranking_rows.append(row.to_dict())

rankings_key = pd.DataFrame(ranking_rows)

rankings_key.to_csv(
    OUTDIR / "01_rankings_key_years.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 4. RANK CHANGES BETWEEN KEY YEARS
# ============================================================

rank_wide = (
    rankings_key
    .pivot(index="GEO", columns="YEAR", values="RANK_YEAR")
)

eiri_wide = (
    rankings_key
    .pivot(index="GEO", columns="YEAR", values="EIRI_0_100")
)

change_rows = []

comparisons = [
    (2007, 2019),
    (2019, 2021),
    (2021, 2023),
    (2007, 2023),
]

for start, end in comparisons:
    for geo in sorted(set(rank_wide.index)):
        r0 = rank_wide.loc[geo, start] if start in rank_wide.columns else np.nan
        r1 = rank_wide.loc[geo, end] if end in rank_wide.columns else np.nan

        e0 = eiri_wide.loc[geo, start] if start in eiri_wide.columns else np.nan
        e1 = eiri_wide.loc[geo, end] if end in eiri_wide.columns else np.nan

        if pd.notna(r0) and pd.notna(r1):
            change_rows.append({
                "GEO": geo,
                "start_year": start,
                "end_year": end,
                "rank_start": r0,
                "rank_end": r1,
                # positivo = peggioramento (sale verso rank 1)
                "rank_worsening": r0 - r1,
                "EIRI_start": e0,
                "EIRI_end": e1,
                "EIRI_change": e1 - e0 if pd.notna(e0) and pd.notna(e1) else np.nan,
            })

rank_changes = pd.DataFrame(change_rows)

rank_changes.to_csv(
    OUTDIR / "02_rank_and_eiri_changes.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 5. PERIOD SUMMARY
# ============================================================

period_rows = []

for period, (start, end) in PERIODS.items():
    sub = core[
        core["YEAR"].between(start, end)
        & core["EIRI_Z"].notna()
    ].copy()

    period_rows.append({
        "period": period,
        "start_year": start,
        "end_year": end,
        "N": len(sub),
        "countries": sub["GEO"].nunique(),
        "mean_EIRI_Z": sub["EIRI_Z"].mean(),
        "median_EIRI_Z": sub["EIRI_Z"].median(),
        "sd_EIRI_Z": sub["EIRI_Z"].std(),
        "mean_EIRI_0_100": sub["EIRI_0_100"].mean(),
        "median_EIRI_0_100": sub["EIRI_0_100"].median(),
    })

period_summary = pd.DataFrame(period_rows)

period_summary.to_csv(
    OUTDIR / "03_period_summary.csv",
    index=False
)


# ============================================================
# 6. PILLAR SUMMARY BY PERIOD
# ============================================================

pillar_period_rows = []

for period, (start, end) in PERIODS.items():
    sub = core[
        core["YEAR"].between(start, end)
    ].copy()

    for pillar in PILLARS:
        vals = sub[pillar].dropna()

        pillar_period_rows.append({
            "period": period,
            "pillar": pillar,
            "pillar_label": PILLAR_LABELS[pillar],
            "N": len(vals),
            "mean": vals.mean(),
            "median": vals.median(),
            "sd": vals.std(),
        })

pillar_period = pd.DataFrame(pillar_period_rows)

pillar_period.to_csv(
    OUTDIR / "04_pillar_summary_by_period.csv",
    index=False
)


# ============================================================
# 7. COUNTRY AVERAGES AND LONG-RUN PROFILES
# ============================================================

country_summary = (
    core.groupby("GEO")
        .agg(
            years=("YEAR", "nunique"),
            valid_eiri=("EIRI_Z", lambda x: x.notna().sum()),
            mean_EIRI_Z=("EIRI_Z", "mean"),
            mean_EIRI_0_100=("EIRI_0_100", "mean"),
            median_EIRI_0_100=("EIRI_0_100", "median"),
            sd_EIRI_0_100=("EIRI_0_100", "std"),
            min_EIRI_0_100=("EIRI_0_100", "min"),
            max_EIRI_0_100=("EIRI_0_100", "max"),
            mean_LABOUR=("LABOUR_Z", "mean"),
            mean_EDUCATION=("EDUCATION_Z", "mean"),
            mean_MATERIAL=("MATERIAL_Z", "mean"),
            mean_SOCIAL=("SOCIAL_Z", "mean"),
        )
        .reset_index()
        .sort_values("mean_EIRI_0_100", ascending=False)
)

country_summary["long_run_rank"] = np.arange(1, len(country_summary) + 1)

country_summary.to_csv(
    OUTDIR / "05_country_long_run_profiles.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 8. OUTLIER COUNTRY-YEARS
# ============================================================

valid = core.dropna(subset=["EIRI_Z"]).copy()

q1 = valid["EIRI_Z"].quantile(.25)
q3 = valid["EIRI_Z"].quantile(.75)
iqr = q3 - q1

lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

valid["OUTLIER_IQR"] = (
    (valid["EIRI_Z"] < lower)
    | (valid["EIRI_Z"] > upper)
)

outliers = valid.loc[
    valid["OUTLIER_IQR"],
    ["GEO", "YEAR", "EIRI_Z", "EIRI_0_100"] + PILLARS
].sort_values("EIRI_Z", ascending=False)

outliers.to_csv(
    OUTDIR / "06_outlier_country_years.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 9. CORE vs EXTENDED RANKING COMPARISON
# ============================================================

if "EIRI_EXT_Z" in extended.columns:
    common = core[
        ["GEO", "YEAR", "EIRI_Z", "EIRI_0_100"]
    ].merge(
        extended[
            ["GEO", "YEAR", "EIRI_EXT_Z", "EIRI_EXT_0_100"]
        ],
        on=["GEO", "YEAR"],
        how="inner"
    )

    common = common.dropna(
        subset=["EIRI_Z", "EIRI_EXT_Z"]
    )

    common["CORE_RANK"] = (
        common.groupby("YEAR")["EIRI_Z"]
              .rank(method="average", ascending=False)
    )

    common["EXT_RANK"] = (
        common.groupby("YEAR")["EIRI_EXT_Z"]
              .rank(method="average", ascending=False)
    )

    common["RANK_DIFF_EXT_MINUS_CORE"] = (
        common["EXT_RANK"] - common["CORE_RANK"]
    )

    common.to_csv(
        OUTDIR / "07_core_extended_country_year_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 10. HEATMAP COUNTRY x YEAR
# ============================================================

heat = core.pivot(
    index="GEO",
    columns="YEAR",
    values="EIRI_0_100"
)

# Ordina paesi dalla vulnerabilità media maggiore alla minore.
country_order = (
    core.groupby("GEO")["EIRI_0_100"]
        .mean()
        .sort_values(ascending=False)
        .index
)

heat = heat.reindex(country_order)

fig, ax = plt.subplots(figsize=(13, 10))

im = ax.imshow(
    heat.to_numpy(),
    aspect="auto",
    cmap="viridis"
)

ax.set_xticks(np.arange(len(heat.columns)))
ax.set_xticklabels(
    [int(y) for y in heat.columns],
    rotation=90
)

ax.set_yticks(np.arange(len(heat.index)))
ax.set_yticklabels(heat.index)

ax.set_xlabel("Year")
ax.set_ylabel("Country")
ax.set_title("EIRI-Core – Country-year vulnerability heatmap")

cbar = fig.colorbar(
    im,
    ax=ax,
    fraction=.025,
    pad=.02
)
cbar.set_label("EIRI (0-100)")

fig.tight_layout()
save_figure(fig, "08_eiri_country_year_heatmap")
plt.close(fig)


# ============================================================
# 11. DISTRIBUTION EIRI
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5.5))

ax.hist(
    valid["EIRI_0_100"],
    bins=20,
    edgecolor="black",
    alpha=.75
)

ax.set_xlabel("EIRI (0-100)")
ax.set_ylabel("Country-years")
ax.set_title("Distribution of EIRI-Core")
ax.grid(axis="y", alpha=.2)

fig.tight_layout()
save_figure(fig, "09_eiri_distribution")
plt.close(fig)


# ============================================================
# 12. EUROPEAN TREND
# ============================================================

annual = (
    core.groupby("YEAR")
        .agg(
            mean_EIRI=("EIRI_0_100", "mean"),
            median_EIRI=("EIRI_0_100", "median"),
            sd_EIRI=("EIRI_0_100", "std"),
            N=("EIRI_0_100", lambda x: x.notna().sum()),
        )
        .reset_index()
)

annual.to_csv(
    OUTDIR / "10_annual_eiri_summary.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(10, 5.5))

ax.plot(
    annual["YEAR"],
    annual["mean_EIRI"],
    marker="o",
    label="Mean"
)

ax.plot(
    annual["YEAR"],
    annual["median_EIRI"],
    marker="o",
    label="Median"
)

ax.axvline(2020, linestyle="--", linewidth=1)
ax.axvline(2022, linestyle=":", linewidth=1)

ax.set_xlabel("Year")
ax.set_ylabel("EIRI (0-100)")
ax.set_title("EIRI-Core – European trend")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=.2)

fig.tight_layout()
save_figure(fig, "11_eiri_european_trend")
plt.close(fig)


# ============================================================
# 13. MEAN PILLAR PROFILE BY PERIOD
# ============================================================

period_order = list(PERIODS.keys())

profile = (
    core.groupby("PERIOD")[PILLARS]
        .mean()
        .reindex(period_order)
)

profile.to_csv(
    OUTDIR / "12_mean_pillar_profile_by_period.csv"
)

x = np.arange(len(PILLARS))
width = .25

fig, ax = plt.subplots(figsize=(10, 6))

for idx, period in enumerate(period_order):
    ax.bar(
        x + (idx - 1) * width,
        profile.loc[period].values,
        width=width,
        label=period
    )

ax.axhline(0, linewidth=.8)

ax.set_xticks(x)
ax.set_xticklabels(
    [PILLAR_LABELS[p] for p in PILLARS]
)

ax.set_ylabel("Mean pillar score")
ax.set_title("EIRI pillars across historical periods")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=.2)

fig.tight_layout()
save_figure(fig, "13_pillar_profiles_by_period")
plt.close(fig)


# ============================================================
# 14. KEY-YEAR RANKING PLOTS
# ============================================================

for year in KEY_YEARS:
    sub = rankings_key[
        rankings_key["YEAR"] == year
    ].sort_values("EIRI_0_100")

    if sub.empty:
        continue

    fig, ax = plt.subplots(figsize=(9, 8))

    ax.barh(
        sub["GEO"],
        sub["EIRI_0_100"]
    )

    ax.set_xlabel("EIRI (0-100)")
    ax.set_ylabel("Country")
    ax.set_title(f"EIRI-Core country ranking – {year}")
    ax.grid(axis="x", alpha=.2)

    fig.tight_layout()
    save_figure(fig, f"14_ranking_{year}")
    plt.close(fig)


# ============================================================
# 15. BIGGEST LONG-RUN MOVERS 2007 -> 2023
# ============================================================

movers = rank_changes[
    (rank_changes["start_year"] == 2007)
    & (rank_changes["end_year"] == 2023)
].copy()

movers = movers.sort_values(
    "EIRI_change",
    ascending=False
)

movers.to_csv(
    OUTDIR / "15_long_run_movers_2007_2023.csv",
    index=False,
    encoding="utf-8-sig"
)

if not movers.empty:
    fig, ax = plt.subplots(figsize=(9, 8))

    plot = movers.sort_values("EIRI_change")

    ax.barh(
        plot["GEO"],
        plot["EIRI_change"]
    )

    ax.axvline(0, linewidth=.8)

    ax.set_xlabel("Change in EIRI (0-100), 2007 → 2023")
    ax.set_ylabel("Country")
    ax.set_title("Long-run change in youth vulnerability")
    ax.grid(axis="x", alpha=.2)

    fig.tight_layout()
    save_figure(fig, "16_long_run_movers_2007_2023")
    plt.close(fig)


# ============================================================
# 16. KEY-YEAR PILLAR PROFILES
# ============================================================

key_profiles = core[
    core["YEAR"].isin(KEY_YEARS)
][["GEO", "YEAR", "EIRI_0_100"] + PILLARS].copy()

key_profiles.to_csv(
    OUTDIR / "17_key_year_country_pillar_profiles.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 17. TABLEAU-READY OUTPUT
# ============================================================

tableau_cols = [
    "GEO",
    "YEAR",
    "PERIOD",
    "EIRI_Z",
    "EIRI_0_100",
    "RANK_YEAR",
    "LABOUR_Z",
    "EDUCATION_Z",
    "MATERIAL_Z",
    "SOCIAL_Z",
    "EIRI_CORE_COVERAGE",
    "EIRI_CORE_N_INDICATORS",
]

if "NEETRATE" in core.columns:
    tableau_cols.append("NEETRATE")

tableau = core[
    [c for c in tableau_cols if c in core.columns]
].copy()

tableau.to_csv(
    OUTDIR / "18_EIRI_TABLEAU_READY.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 18. CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 76)
print("INTERPRETATION SUMMARY")
print("=" * 76)

print("\nPeriod summary:")
print(
    period_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\nTop 10 long-run mean vulnerability:")
print(
    country_summary[
        ["long_run_rank", "GEO", "mean_EIRI_0_100"]
    ].head(10).to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

print("\nLowest 10 long-run mean vulnerability:")
print(
    country_summary[
        ["long_run_rank", "GEO", "mean_EIRI_0_100"]
    ].tail(10).to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

print("\nOutlier country-years:")
print(len(outliers))

if not movers.empty:
    print("\nLargest increases in EIRI, 2007 → 2023:")
    print(
        movers[
            ["GEO", "EIRI_start", "EIRI_end", "EIRI_change"]
        ].head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

    print("\nLargest decreases in EIRI, 2007 → 2023:")
    print(
        movers[
            ["GEO", "EIRI_start", "EIRI_end", "EIRI_change"]
        ].tail(10).sort_values("EIRI_change").to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

print("\nOutput directory:")
print(OUTDIR)
