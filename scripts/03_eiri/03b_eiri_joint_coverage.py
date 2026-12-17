"""
03b_eiri_joint_coverage.py
Joint-coverage diagnostics for the EIRI-Core candidate indicator set.

Purpose
-------
This script does NOT build the EIRI yet.
It evaluates whether the 11 proposed Core indicators can support a
longitudinal composite index over 2004-2023 without arbitrary imputation.

Core candidate indicators
-------------------------
Labour-market exclusion:
    UNEMP, INAC, OVQ

Education & human capital:
    DROPOUT, TERED

Material deprivation & inequality:
    AROPE, HOUSE, GINI, GDP

Social protection & opportunities:
    FAMEXP, INTERNET

Main outputs
------------
- joint_coverage_country_year.csv
- joint_coverage_by_year.csv
- joint_coverage_distribution.csv
- candidate_period_comparison.csv
- pillar_coverage_country_year.csv
- pillar_coverage_by_year.csv
- figures:
    * full-completeness by year
    * mean indicator coverage by year
    * coverage distribution by year
    * candidate-period comparison

Methodological note
-------------------
The goal is to choose the longest historical window with sufficiently
stable and homogeneous coverage. Missing values are NOT imputed here.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 0. CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
OUTDIR = SCRIPT_DIR.parents[1] / "outputs" / "eiri" / "03b_eiri_joint_coverage" / "eiri_joint_coverage"
OUTDIR.mkdir(exist_ok=True)

FILE = SCRIPT_DIR.parents[1] / "data" / "Master_Panel_TEST_VALIDATO.xlsx"
if not FILE.is_file():
    raise FileNotFoundError(FILE)

CORE_VARS = [
    "UNEMP",
    "INAC",
    "OVQ",
    "DROPOUT",
    "TERED",
    "AROPE",
    "HOUSE",
    "GINI",
    "GDP",
    "FAMEXP",
    "INTERNET",
]

PILLARS = {
    "LABOUR": [
        "UNEMP",
        "INAC",
        "OVQ",
    ],
    "EDUCATION": [
        "DROPOUT",
        "TERED",
    ],
    "MATERIAL": [
        "AROPE",
        "HOUSE",
        "GINI",
        "GDP",
    ],
    "SOCIAL": [
        "FAMEXP",
        "INTERNET",
    ],
}

# Candidate periods to compare explicitly.
CANDIDATE_START_YEARS = [
    2004,
    2007,
    2008,
    2011,
]

END_YEAR = 2023


# ============================================================
# 1. LOAD DATA
# ============================================================

print(f"Dataset utilizzato: {FILE.name}")

xls = pd.ExcelFile(FILE)
sheet = "Panel" if "Panel" in xls.sheet_names else xls.sheet_names[0]

df = pd.read_excel(FILE, sheet_name=sheet)

required = ["GEO", "YEAR"] + CORE_VARS
missing_columns = [c for c in required if c not in df.columns]

if missing_columns:
    raise KeyError(
        "Colonne mancanti nel dataset:\n"
        + "\n".join(missing_columns)
    )

df["YEAR"] = pd.to_numeric(df["YEAR"], errors="coerce")

print("\n" + "=" * 72)
print("MASTER PANEL")
print("=" * 72)
print(f"Foglio: {sheet}")
print(f"Osservazioni: {len(df)}")
print(f"Paesi: {df['GEO'].nunique()}")
print(f"Periodo: {int(df['YEAR'].min())}-{int(df['YEAR'].max())}")


# ============================================================
# 2. COUNTRY-YEAR JOINT COVERAGE
# ============================================================

coverage = df[["GEO", "YEAR"] + CORE_VARS].copy()

coverage["N_CORE_AVAILABLE"] = coverage[CORE_VARS].notna().sum(axis=1)
coverage["N_CORE_MISSING"] = len(CORE_VARS) - coverage["N_CORE_AVAILABLE"]
coverage["CORE_COVERAGE_PCT"] = (
    coverage["N_CORE_AVAILABLE"] / len(CORE_VARS) * 100
)
coverage["COMPLETE_11_OF_11"] = coverage["N_CORE_AVAILABLE"].eq(len(CORE_VARS))
coverage["AT_LEAST_10_OF_11"] = coverage["N_CORE_AVAILABLE"].ge(10)
coverage["AT_LEAST_9_OF_11"] = coverage["N_CORE_AVAILABLE"].ge(9)

# Missing-indicator list for transparent inspection.
def missing_list(row):
    return ", ".join([v for v in CORE_VARS if pd.isna(row[v])])

coverage["MISSING_CORE_VARS"] = coverage.apply(missing_list, axis=1)

coverage.to_csv(
    OUTDIR / "01_joint_coverage_country_year.csv",
    index=False
)


# ============================================================
# 3. DISTRIBUTION OF 11/11, 10/11, 9/11...
# ============================================================

dist = (
    coverage["N_CORE_AVAILABLE"]
    .value_counts()
    .sort_index(ascending=False)
    .rename_axis("n_indicators_available")
    .reset_index(name="n_country_years")
)

dist["share_pct"] = (
    dist["n_country_years"] / len(coverage) * 100
)

dist.to_csv(
    OUTDIR / "02_joint_coverage_distribution.csv",
    index=False
)

print("\n" + "=" * 72)
print("JOINT COVERAGE DISTRIBUTION")
print("=" * 72)
print(
    dist.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)


# ============================================================
# 4. JOINT COVERAGE BY YEAR
# ============================================================

year_rows = []

for year, g in coverage.groupby("YEAR"):
    year_rows.append({
        "YEAR": int(year),
        "N": len(g),
        "countries": g["GEO"].nunique(),
        "mean_indicators_available": g["N_CORE_AVAILABLE"].mean(),
        "mean_core_coverage_pct": g["CORE_COVERAGE_PCT"].mean(),
        "complete_11_of_11_n": int(g["COMPLETE_11_OF_11"].sum()),
        "complete_11_of_11_pct": g["COMPLETE_11_OF_11"].mean() * 100,
        "at_least_10_of_11_n": int(g["AT_LEAST_10_OF_11"].sum()),
        "at_least_10_of_11_pct": g["AT_LEAST_10_OF_11"].mean() * 100,
        "at_least_9_of_11_n": int(g["AT_LEAST_9_OF_11"].sum()),
        "at_least_9_of_11_pct": g["AT_LEAST_9_OF_11"].mean() * 100,
        "min_indicators_available": int(g["N_CORE_AVAILABLE"].min()),
        "max_indicators_available": int(g["N_CORE_AVAILABLE"].max()),
    })

year_summary = pd.DataFrame(year_rows)

year_summary.to_csv(
    OUTDIR / "03_joint_coverage_by_year.csv",
    index=False
)

print("\n" + "=" * 72)
print("JOINT COVERAGE BY YEAR")
print("=" * 72)

print(
    year_summary[
        [
            "YEAR",
            "mean_indicators_available",
            "complete_11_of_11_pct",
            "at_least_10_of_11_pct",
            "at_least_9_of_11_pct",
            "min_indicators_available",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)


# ============================================================
# 5. PILLAR-LEVEL COVERAGE
# ============================================================

pillar_cov = df[["GEO", "YEAR"]].copy()

for pillar, vars_ in PILLARS.items():
    pillar_cov[f"{pillar}_N_AVAILABLE"] = df[vars_].notna().sum(axis=1)
    pillar_cov[f"{pillar}_N_TOTAL"] = len(vars_)
    pillar_cov[f"{pillar}_COVERAGE_PCT"] = (
        pillar_cov[f"{pillar}_N_AVAILABLE"] / len(vars_) * 100
    )
    pillar_cov[f"{pillar}_COMPLETE"] = (
        pillar_cov[f"{pillar}_N_AVAILABLE"] == len(vars_)
    )

pillar_cov.to_csv(
    OUTDIR / "04_pillar_coverage_country_year.csv",
    index=False
)

pillar_year_rows = []

for year, g in pillar_cov.groupby("YEAR"):
    row = {
        "YEAR": int(year),
        "N": len(g),
    }

    for pillar in PILLARS:
        row[f"{pillar}_complete_pct"] = (
            g[f"{pillar}_COMPLETE"].mean() * 100
        )
        row[f"{pillar}_mean_coverage_pct"] = (
            g[f"{pillar}_COVERAGE_PCT"].mean()
        )

    pillar_year_rows.append(row)

pillar_year = pd.DataFrame(pillar_year_rows)

pillar_year.to_csv(
    OUTDIR / "05_pillar_coverage_by_year.csv",
    index=False
)


# ============================================================
# 6. CANDIDATE PERIOD COMPARISON
# ============================================================

period_rows = []

for start in CANDIDATE_START_YEARS:
    sample = coverage[
        (coverage["YEAR"] >= start)
        & (coverage["YEAR"] <= END_YEAR)
    ].copy()

    if sample.empty:
        continue

    period_rows.append({
        "period": f"{start}-{END_YEAR}",
        "start_year": start,
        "end_year": END_YEAR,
        "N": len(sample),
        "countries": sample["GEO"].nunique(),
        "years": sample["YEAR"].nunique(),
        "mean_core_coverage_pct": sample["CORE_COVERAGE_PCT"].mean(),
        "complete_11_of_11_pct": sample["COMPLETE_11_OF_11"].mean() * 100,
        "at_least_10_of_11_pct": sample["AT_LEAST_10_OF_11"].mean() * 100,
        "at_least_9_of_11_pct": sample["AT_LEAST_9_OF_11"].mean() * 100,
        "min_indicators_available": int(sample["N_CORE_AVAILABLE"].min()),
        "country_years_with_lt9": int((sample["N_CORE_AVAILABLE"] < 9).sum()),
        "country_years_with_lt10": int((sample["N_CORE_AVAILABLE"] < 10).sum()),
    })

period_comparison = pd.DataFrame(period_rows)

period_comparison.to_csv(
    OUTDIR / "06_candidate_period_comparison.csv",
    index=False
)

print("\n" + "=" * 72)
print("CANDIDATE PERIOD COMPARISON")
print("=" * 72)

print(
    period_comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)


# ============================================================
# 7. COUNTRY-LEVEL COVERAGE
# ============================================================

country_rows = []

for country, g in coverage.groupby("GEO"):
    country_rows.append({
        "GEO": country,
        "N": len(g),
        "mean_core_coverage_pct": g["CORE_COVERAGE_PCT"].mean(),
        "complete_11_of_11_pct": g["COMPLETE_11_OF_11"].mean() * 100,
        "at_least_10_of_11_pct": g["AT_LEAST_10_OF_11"].mean() * 100,
        "at_least_9_of_11_pct": g["AT_LEAST_9_OF_11"].mean() * 100,
        "min_indicators_available": int(g["N_CORE_AVAILABLE"].min()),
    })

country_summary = pd.DataFrame(country_rows).sort_values(
    "mean_core_coverage_pct"
)

country_summary.to_csv(
    OUTDIR / "07_joint_coverage_by_country.csv",
    index=False
)


# ============================================================
# 8. WHICH INDICATORS DRIVE MISSINGNESS?
# ============================================================

missing_rows = []

for v in CORE_VARS:
    miss = df[df[v].isna()]

    missing_rows.append({
        "indicator": v,
        "n_missing": len(miss),
        "missing_pct": len(miss) / len(df) * 100,
        "countries_affected": miss["GEO"].nunique(),
        "first_missing_year": miss["YEAR"].min() if len(miss) else np.nan,
        "last_missing_year": miss["YEAR"].max() if len(miss) else np.nan,
    })

missing_drivers = pd.DataFrame(missing_rows).sort_values(
    "missing_pct",
    ascending=False
)

missing_drivers.to_csv(
    OUTDIR / "08_core_missingness_drivers.csv",
    index=False
)


# ============================================================
# 9. GRAPH: COMPLETE 11/11 BY YEAR
# ============================================================

fig, ax = plt.subplots(figsize=(10, 5.5))

ax.plot(
    year_summary["YEAR"],
    year_summary["complete_11_of_11_pct"],
    marker="o",
    linewidth=1.8
)

ax.set_ylim(0, 100)
ax.set_xlabel("Year")
ax.set_ylabel("Country-years complete on all 11 Core indicators (%)")
ax.set_title("EIRI-Core – Complete-case coverage by year")
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(
    OUTDIR / "09_complete_11_by_year.png",
    dpi=300,
    bbox_inches="tight"
)
fig.savefig(
    OUTDIR / "09_complete_11_by_year.pdf",
    bbox_inches="tight"
)
plt.close(fig)


# ============================================================
# 10. GRAPH: MEAN COVERAGE BY YEAR
# ============================================================

fig, ax = plt.subplots(figsize=(10, 5.5))

ax.plot(
    year_summary["YEAR"],
    year_summary["mean_core_coverage_pct"],
    marker="o",
    linewidth=1.8
)

ax.axhline(90, linestyle="--", linewidth=1)
ax.axhline(80, linestyle=":", linewidth=1)

ax.set_ylim(0, 100)
ax.set_xlabel("Year")
ax.set_ylabel("Mean Core indicator coverage (%)")
ax.set_title("EIRI-Core – Mean joint indicator coverage by year")
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(
    OUTDIR / "10_mean_coverage_by_year.png",
    dpi=300,
    bbox_inches="tight"
)
fig.savefig(
    OUTDIR / "10_mean_coverage_by_year.pdf",
    bbox_inches="tight"
)
plt.close(fig)


# ============================================================
# 11. GRAPH: COVERAGE DISTRIBUTION BY YEAR
# ============================================================

years = sorted(coverage["YEAR"].dropna().unique())

data_for_box = [
    coverage.loc[
        coverage["YEAR"] == year,
        "N_CORE_AVAILABLE"
    ].values
    for year in years
]

fig, ax = plt.subplots(figsize=(12, 6))

ax.boxplot(
    data_for_box,
    tick_labels=[int(y) for y in years],
    showfliers=False
)

ax.set_ylim(0, len(CORE_VARS) + 0.5)
ax.set_xlabel("Year")
ax.set_ylabel("Number of Core indicators available")
ax.set_title("EIRI-Core – Country-year joint coverage distribution")
ax.tick_params(axis="x", rotation=90)
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUTDIR / "11_coverage_distribution_by_year.png",
    dpi=300,
    bbox_inches="tight"
)
fig.savefig(
    OUTDIR / "11_coverage_distribution_by_year.pdf",
    bbox_inches="tight"
)
plt.close(fig)


# ============================================================
# 12. GRAPH: CANDIDATE PERIOD COMPARISON
# ============================================================

fig, ax = plt.subplots(figsize=(8.5, 5.5))

x = np.arange(len(period_comparison))

ax.plot(
    x,
    period_comparison["complete_11_of_11_pct"],
    marker="o",
    label="11/11 complete"
)

ax.plot(
    x,
    period_comparison["at_least_10_of_11_pct"],
    marker="o",
    label="At least 10/11"
)

ax.plot(
    x,
    period_comparison["at_least_9_of_11_pct"],
    marker="o",
    label="At least 9/11"
)

ax.set_xticks(x)
ax.set_xticklabels(period_comparison["period"])
ax.set_ylim(0, 100)
ax.set_ylabel("Country-years meeting coverage rule (%)")
ax.set_xlabel("Candidate EIRI period")
ax.set_title("EIRI-Core – Candidate period coverage")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUTDIR / "12_candidate_period_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
fig.savefig(
    OUTDIR / "12_candidate_period_comparison.pdf",
    bbox_inches="tight"
)
plt.close(fig)


# ============================================================
# 13. TEXT REPORT
# ============================================================

report = []

report.append("EIRI CORE – JOINT COVERAGE DIAGNOSTICS")
report.append("=" * 64)
report.append(f"Dataset: {FILE.name}")
report.append(f"Core indicators: {len(CORE_VARS)}")
report.append(", ".join(CORE_VARS))
report.append("")
report.append("The script does not impute missing observations.")
report.append("The goal is to select the longest period with sufficiently")
report.append("homogeneous coverage before fixing the EIRI missing-data rule.")
report.append("")
report.append("Candidate periods evaluated:")
for start in CANDIDATE_START_YEARS:
    report.append(f"- {start}-{END_YEAR}")
report.append("")
report.append("Interpretation guide:")
report.append("- 11/11 = strict complete-case EIRI")
report.append("- >=10/11 = one missing Core indicator at most")
report.append("- >=9/11 = two missing Core indicators at most")
report.append("")
report.append("Do NOT choose the final rule automatically.")
report.append("Review temporal concentration of missingness and pillar coverage")
report.append("before fixing the EIRI specification.")

(OUTDIR / "13_README_JOINT_COVERAGE.txt").write_text(
    "\n".join(report),
    encoding="utf-8"
)


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("JOINT COVERAGE DIAGNOSTICS COMPLETED")
print("=" * 72)

print(f"Output directory: {OUTDIR}")

print("\nFile principali da guardare:")
print("  03_joint_coverage_by_year.csv")
print("  05_pillar_coverage_by_year.csv")
print("  06_candidate_period_comparison.csv")
print("  08_core_missingness_drivers.csv")
