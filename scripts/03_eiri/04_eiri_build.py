"""
04_eiri_build.py
================
Costruzione dell'European Index of Risk and Inclusion (EIRI).

SPECIFICA CONGELATA
-------------------
EIRI-Core:
    periodo: 2007-2023
    paesi: tutti quelli disponibili nel master panel
    standardizzazione: pooled z-score sul campione 2007-2023
    weighting: equal weighting dei 4 pilastri (25% ciascuno)
    missing rule pillar-aware:
        LABOUR:    >= 2/3 indicatori
        EDUCATION: 2/2
        MATERIAL:  >= 3/4
        SOCIAL:    2/2
    EIRI calcolato solo se tutti e quattro i pilastri sono validi.

EIRI-CC:
    robustness strict complete case 11/11.
    Usa gli STESSI parametri di standardizzazione dell'EIRI-Core.

EIRI-Extended:
    periodo: 2011-2023
    aggiunge HEALTH & SOCIAL DISTRESS:
        SUICIDE, CRIME
    cinque pilastri, equal weighting (20% ciascuno).
    Per comparabilità, gli 11 indicatori Core mantengono la standardizzazione
    pooled 2007-2023; SUICIDE e CRIME sono standardizzati pooled 2011-2023.

IMPORTANTE
----------
NEETRATE e le sue decomposizioni NON entrano nell'indice.
Saranno utilizzate nel modulo 05_eiri_validation.py.

Lo script conserva:
    - score standardizzati/raw (EIRI_Z);
    - versione 0-100 per comunicazione/visualizzazione;
    - sub-indici;
    - coverage flags;
    - ranking annuali;
    - parametri di standardizzazione.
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
OUTDIR = SCRIPT_DIR.parents[1] / "outputs" / "eiri" / "04_eiri_build" / "eiri_outputs"
OUTDIR.mkdir(exist_ok=True)

FILE = SCRIPT_DIR.parents[1] / "data" / "Master_Panel_TEST_VALIDATO.xlsx"
if not FILE.is_file():
    raise FileNotFoundError(FILE)

CORE_START = 2007
CORE_END = 2023
EXT_START = 2011

PILLARS = {
    "LABOUR": {
        "vars": ["UNEMP", "INAC", "OVQ"],
        "min_available": 2,
    },
    "EDUCATION": {
        "vars": ["DROPOUT", "TERED"],
        "min_available": 2,
    },
    "MATERIAL": {
        "vars": ["AROPE", "HOUSE", "GINI", "GDP"],
        "min_available": 3,
    },
    "SOCIAL": {
        "vars": ["FAMEXP", "INTERNET"],
        "min_available": 2,
    },
}

DISTRESS_VARS = ["SUICIDE", "CRIME"]
DISTRESS_MIN_AVAILABLE = 2

CORE_VARS = [
    v
    for p in PILLARS.values()
    for v in p["vars"]
]

# +1 = valore maggiore => maggiore vulnerabilità
# -1 = valore maggiore => minore vulnerabilità
DIRECTION = {
    "UNEMP": +1,
    "INAC": +1,
    "OVQ": +1,
    "DROPOUT": +1,
    "TERED": -1,
    "AROPE": +1,
    "HOUSE": +1,
    "GINI": +1,
    "GDP": -1,
    "FAMEXP": -1,
    "INTERNET": -1,
    "SUICIDE": +1,
    "CRIME": +1,
}


# ============================================================
# 1. LETTURA PANEL
# ============================================================

print(f"Dataset utilizzato: {FILE.name}")

xls = pd.ExcelFile(FILE)
sheet = "Panel" if "Panel" in xls.sheet_names else xls.sheet_names[0]
df = pd.read_excel(FILE, sheet_name=sheet)

required = ["GEO", "YEAR"] + CORE_VARS + DISTRESS_VARS
missing_cols = [c for c in required if c not in df.columns]
if missing_cols:
    raise KeyError(f"Colonne mancanti: {missing_cols}")

df["YEAR"] = pd.to_numeric(df["YEAR"], errors="coerce")

core = df.loc[
    df["YEAR"].between(CORE_START, CORE_END)
].copy()

print("\n" + "=" * 72)
print("EIRI BUILD")
print("=" * 72)
print(f"Core period: {CORE_START}-{CORE_END}")
print(f"Country-years nel frame Core: {len(core)}")
print(f"Paesi: {core['GEO'].nunique()}")


# ============================================================
# 2. PARAMETRI POOLED DI STANDARDIZZAZIONE
# ============================================================

params_rows = []

for v in CORE_VARS:
    mean = core[v].mean(skipna=True)
    sd = core[v].std(skipna=True, ddof=1)

    if pd.isna(sd) or sd == 0:
        raise ValueError(f"Deviazione standard non valida per {v}: {sd}")

    params_rows.append({
        "indicator": v,
        "reference_period": f"{CORE_START}-{CORE_END}",
        "mean": mean,
        "sd": sd,
        "risk_direction": DIRECTION[v],
    })

params = pd.DataFrame(params_rows)
params.to_csv(
    OUTDIR / "01_standardization_parameters_core.csv",
    index=False
)

param_map = params.set_index("indicator")[["mean", "sd"]].to_dict("index")


# ============================================================
# 3. Z-SCORE ORIENTATI AL RISCHIO
# ============================================================

for v in CORE_VARS:
    mu = param_map[v]["mean"]
    sd = param_map[v]["sd"]

    core[f"Z_{v}"] = (core[v] - mu) / sd
    core[f"RISKZ_{v}"] = core[f"Z_{v}"] * DIRECTION[v]


# ============================================================
# 4. COSTRUZIONE PILASTRI + COVERAGE RULE
# ============================================================

pillar_score_cols = []
pillar_valid_cols = []

for pillar, spec in PILLARS.items():
    vars_ = spec["vars"]
    min_avail = spec["min_available"]

    risk_cols = [f"RISKZ_{v}" for v in vars_]

    core[f"{pillar}_N_AVAILABLE"] = core[risk_cols].notna().sum(axis=1)
    core[f"{pillar}_COVERAGE"] = (
        core[f"{pillar}_N_AVAILABLE"] / len(vars_)
    )
    core[f"{pillar}_VALID"] = (
        core[f"{pillar}_N_AVAILABLE"] >= min_avail
    )

    # Media dei soli indicatori disponibili, ma soltanto se il pilastro
    # soddisfa la soglia minima prestabilita.
    raw_mean = core[risk_cols].mean(axis=1, skipna=True)

    core[f"{pillar}_Z"] = raw_mean.where(
        core[f"{pillar}_VALID"]
    )

    pillar_score_cols.append(f"{pillar}_Z")
    pillar_valid_cols.append(f"{pillar}_VALID")


# ============================================================
# 5. EIRI-CORE
# ============================================================

core["EIRI_CORE_VALID"] = core[pillar_valid_cols].all(axis=1)
core["EIRI_CORE_N_INDICATORS"] = core[
    [f"RISKZ_{v}" for v in CORE_VARS]
].notna().sum(axis=1)

core["EIRI_CORE_COVERAGE"] = (
    core["EIRI_CORE_N_INDICATORS"] / len(CORE_VARS)
)

# Equal weighting dei pilastri: ciascun pilastro pesa 25%.
core["EIRI_Z"] = core[pillar_score_cols].mean(axis=1).where(
    core["EIRI_CORE_VALID"]
)


# ============================================================
# 6. STRICT COMPLETE-CASE ROBUSTNESS
# ============================================================

core["EIRI_CC_VALID"] = core["EIRI_CORE_N_INDICATORS"].eq(len(CORE_VARS))

# Stessi z-score e stessi pesi: cambia SOLO la regola sui missing.
core["EIRI_CC_Z"] = core[pillar_score_cols].mean(axis=1).where(
    core["EIRI_CC_VALID"]
)


# ============================================================
# 7. SCALING 0-100
# ============================================================

# Min-max sul supporto osservato dell'EIRI-Core.
# Manteniamo SEMPRE EIRI_Z come misura analitica principale.
valid_core = core["EIRI_Z"].dropna()

if valid_core.empty:
    raise ValueError("Nessun EIRI-Core valido.")

eiri_min = valid_core.min()
eiri_max = valid_core.max()

if eiri_max == eiri_min:
    raise ValueError("EIRI_Z non presenta variazione.")

def scale_0_100(series, lo, hi):
    return 100 * (series - lo) / (hi - lo)

core["EIRI_0_100"] = scale_0_100(
    core["EIRI_Z"], eiri_min, eiri_max
)

# EIRI-CC viene scalato con GLI STESSI estremi del Core,
# così i valori restano direttamente confrontabili.
core["EIRI_CC_0_100"] = scale_0_100(
    core["EIRI_CC_Z"], eiri_min, eiri_max
)


# ============================================================
# 8. RANKING ANNUALE
# ============================================================

# 1 = maggiore vulnerabilità.
core["EIRI_RANK_YEAR"] = (
    core.groupby("YEAR")["EIRI_0_100"]
        .rank(method="min", ascending=False)
)

core["EIRI_PERCENTILE_YEAR"] = (
    core.groupby("YEAR")["EIRI_0_100"]
        .rank(method="average", pct=True)
)


# ============================================================
# 9. EIRI-EXTENDED 2011-2023
# ============================================================

extended = core.loc[
    core["YEAR"].between(EXT_START, CORE_END)
].copy()

distress_param_rows = []

for v in DISTRESS_VARS:
    mu = extended[v].mean(skipna=True)
    sd = extended[v].std(skipna=True, ddof=1)

    if pd.isna(sd) or sd == 0:
        raise ValueError(f"Deviazione standard non valida per {v}: {sd}")

    distress_param_rows.append({
        "indicator": v,
        "reference_period": f"{EXT_START}-{CORE_END}",
        "mean": mu,
        "sd": sd,
        "risk_direction": DIRECTION[v],
    })

    extended[f"Z_{v}"] = (extended[v] - mu) / sd
    extended[f"RISKZ_{v}"] = extended[f"Z_{v}"] * DIRECTION[v]

distress_params = pd.DataFrame(distress_param_rows)
distress_params.to_csv(
    OUTDIR / "02_standardization_parameters_distress.csv",
    index=False
)

extended["DISTRESS_N_AVAILABLE"] = extended[
    [f"RISKZ_{v}" for v in DISTRESS_VARS]
].notna().sum(axis=1)

extended["DISTRESS_COVERAGE"] = (
    extended["DISTRESS_N_AVAILABLE"] / len(DISTRESS_VARS)
)

extended["DISTRESS_VALID"] = (
    extended["DISTRESS_N_AVAILABLE"] >= DISTRESS_MIN_AVAILABLE
)

extended["DISTRESS_Z"] = extended[
    [f"RISKZ_{v}" for v in DISTRESS_VARS]
].mean(axis=1).where(extended["DISTRESS_VALID"])

extended["EIRI_EXT_VALID"] = (
    extended["EIRI_CORE_VALID"] & extended["DISTRESS_VALID"]
)

ext_pillars = pillar_score_cols + ["DISTRESS_Z"]

# Equal weighting: 5 pilastri => 20% ciascuno.
extended["EIRI_EXT_Z"] = extended[ext_pillars].mean(axis=1).where(
    extended["EIRI_EXT_VALID"]
)

valid_ext = extended["EIRI_EXT_Z"].dropna()

if not valid_ext.empty:
    ext_min = valid_ext.min()
    ext_max = valid_ext.max()

    extended["EIRI_EXT_0_100"] = scale_0_100(
        extended["EIRI_EXT_Z"], ext_min, ext_max
    )

    extended["EIRI_EXT_RANK_YEAR"] = (
        extended.groupby("YEAR")["EIRI_EXT_0_100"]
                .rank(method="min", ascending=False)
    )
else:
    ext_min = np.nan
    ext_max = np.nan
    extended["EIRI_EXT_0_100"] = np.nan
    extended["EIRI_EXT_RANK_YEAR"] = np.nan


# ============================================================
# 10. SUMMARY / QUALITY CONTROL
# ============================================================

summary = pd.DataFrame({
    "metric": [
        "Core frame country-years",
        "Valid EIRI-Core",
        "Valid EIRI-Core (%)",
        "Strict complete cases",
        "Strict complete cases (%)",
        "Extended frame country-years",
        "Valid EIRI-Extended",
        "Valid EIRI-Extended (%)",
        "EIRI-Core observed min Z",
        "EIRI-Core observed max Z",
        "EIRI-Extended observed min Z",
        "EIRI-Extended observed max Z",
    ],
    "value": [
        len(core),
        int(core["EIRI_CORE_VALID"].sum()),
        core["EIRI_CORE_VALID"].mean() * 100,
        int(core["EIRI_CC_VALID"].sum()),
        core["EIRI_CC_VALID"].mean() * 100,
        len(extended),
        int(extended["EIRI_EXT_VALID"].sum()),
        extended["EIRI_EXT_VALID"].mean() * 100,
        eiri_min,
        eiri_max,
        ext_min,
        ext_max,
    ]
})

summary.to_csv(
    OUTDIR / "03_eiri_build_summary.csv",
    index=False
)

annual = (
    core.groupby("YEAR")
        .agg(
            N=("GEO", "size"),
            valid_core=("EIRI_CORE_VALID", "sum"),
            valid_cc=("EIRI_CC_VALID", "sum"),
            mean_EIRI_Z=("EIRI_Z", "mean"),
            median_EIRI_Z=("EIRI_Z", "median"),
            mean_EIRI_0_100=("EIRI_0_100", "mean"),
            sd_EIRI_Z=("EIRI_Z", "std"),
        )
        .reset_index()
)

annual["valid_core_pct"] = 100 * annual["valid_core"] / annual["N"]
annual["valid_cc_pct"] = 100 * annual["valid_cc"] / annual["N"]

annual.to_csv(
    OUTDIR / "04_eiri_annual_summary.csv",
    index=False
)


# ============================================================
# 11. CORE vs COMPLETE-CASE CORRELATION
# ============================================================

cc_compare = core.loc[
    core["EIRI_CC_VALID"],
    ["GEO", "YEAR", "EIRI_Z", "EIRI_CC_Z",
     "EIRI_0_100", "EIRI_CC_0_100"]
].copy()

if len(cc_compare) > 1:
    pearson_core_cc = cc_compare["EIRI_Z"].corr(
        cc_compare["EIRI_CC_Z"],
        method="pearson"
    )
    spearman_core_cc = cc_compare["EIRI_Z"].corr(
        cc_compare["EIRI_CC_Z"],
        method="spearman"
    )
else:
    pearson_core_cc = np.nan
    spearman_core_cc = np.nan

pd.DataFrame({
    "comparison": ["Core vs Complete Case"],
    "N": [len(cc_compare)],
    "pearson": [pearson_core_cc],
    "spearman": [spearman_core_cc],
}).to_csv(
    OUTDIR / "05_core_vs_complete_case.csv",
    index=False
)


# ============================================================
# 12. OUTPUT DATASET
# ============================================================

core.to_csv(
    OUTDIR / "EIRI_CORE_2007_2023.csv",
    index=False,
    encoding="utf-8-sig"
)

extended.to_csv(
    OUTDIR / "EIRI_EXTENDED_2011_2023.csv",
    index=False,
    encoding="utf-8-sig"
)

# Dataset compatto pronto per Tableau / analisi successive.
compact_cols = [
    "GEO", "YEAR",
    "LABOUR_Z", "EDUCATION_Z", "MATERIAL_Z", "SOCIAL_Z",
    "LABOUR_COVERAGE", "EDUCATION_COVERAGE",
    "MATERIAL_COVERAGE", "SOCIAL_COVERAGE",
    "EIRI_CORE_N_INDICATORS", "EIRI_CORE_COVERAGE",
    "EIRI_CORE_VALID", "EIRI_Z", "EIRI_0_100",
    "EIRI_RANK_YEAR", "EIRI_PERCENTILE_YEAR",
    "EIRI_CC_VALID", "EIRI_CC_Z", "EIRI_CC_0_100",
]

# Aggiungiamo NEETRATE al dataset compatto SOLO come variabile esterna,
# se presente. Non è stata utilizzata nella costruzione dell'indice.
if "NEETRATE" in core.columns:
    compact_cols.append("NEETRATE")

compact = core[compact_cols].copy()

compact.to_csv(
    OUTDIR / "EIRI_ANALYTIC_DATASET.csv",
    index=False,
    encoding="utf-8-sig"
)

try:
    compact.to_excel(
        OUTDIR / "EIRI_ANALYTIC_DATASET.xlsx",
        index=False
    )
except Exception as exc:
    print(f"Avviso: export Excel non riuscito: {exc}")


# ============================================================
# 13. GRAFICI
# ============================================================

# Trend medio europeo
fig, ax = plt.subplots(figsize=(10, 5.5))
ax.plot(
    annual["YEAR"],
    annual["mean_EIRI_0_100"],
    marker="o"
)
ax.axvline(2020, linestyle="--", linewidth=1)
ax.axvline(2022, linestyle=":", linewidth=1)
ax.set_xlabel("Year")
ax.set_ylabel("Mean EIRI (0-100)")
ax.set_title("EIRI-Core – European mean over time")
ax.grid(axis="y", alpha=.2)
fig.tight_layout()
fig.savefig(
    OUTDIR / "06_eiri_european_trend.png",
    dpi=300,
    bbox_inches="tight"
)
fig.savefig(
    OUTDIR / "06_eiri_european_trend.pdf",
    bbox_inches="tight"
)
plt.close(fig)

# Coverage nel tempo
fig, ax = plt.subplots(figsize=(10, 5.5))
ax.plot(
    annual["YEAR"],
    annual["valid_core_pct"],
    marker="o",
    label="Pillar-aware Core"
)
ax.plot(
    annual["YEAR"],
    annual["valid_cc_pct"],
    marker="o",
    label="Strict 11/11"
)
ax.set_ylim(0, 100)
ax.set_xlabel("Year")
ax.set_ylabel("Valid country-years (%)")
ax.set_title("EIRI-Core – Validity coverage by year")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=.2)
fig.tight_layout()
fig.savefig(
    OUTDIR / "07_eiri_validity_coverage.png",
    dpi=300,
    bbox_inches="tight"
)
fig.savefig(
    OUTDIR / "07_eiri_validity_coverage.pdf",
    bbox_inches="tight"
)
plt.close(fig)


# ============================================================
# 14. METADATA / SPECIFICATION
# ============================================================

spec_text = f"""
EIRI v1.0 - FROZEN BUILD SPECIFICATION
======================================

CORE PERIOD
-----------
{CORE_START}-{CORE_END}

CORE INDICATORS
---------------
LABOUR:
  UNEMP (+), INAC (+), OVQ (+)
  minimum availability: 2/3

EDUCATION:
  DROPOUT (+), TERED (-)
  minimum availability: 2/2

MATERIAL:
  AROPE (+), HOUSE (+), GINI (+), GDP (-)
  minimum availability: 3/4

SOCIAL:
  FAMEXP (-), INTERNET (-)
  minimum availability: 2/2

STANDARDIZATION
---------------
Pooled z-scores over {CORE_START}-{CORE_END}.
Protective indicators are sign-reversed after standardization.

WEIGHTING
---------
Within-pillar: equal weight among available eligible indicators.
Across pillars: equal weight, 25% each.

MISSING DATA
------------
No statistical imputation.
EIRI-Core is computed only if all four pillars satisfy their
pre-specified minimum-availability rule.

ROBUSTNESS
----------
EIRI-CC requires all 11/11 Core indicators.

EXTENDED INDEX
--------------
Period: {EXT_START}-{CORE_END}.
Adds DISTRESS pillar:
  SUICIDE (+), CRIME (+)
Both required.
Five pillars receive 20% each.

SCALING
-------
EIRI_Z is retained as the analytical score.
EIRI_0_100 is a min-max transformation based on the observed
Core support over {CORE_START}-{CORE_END}.
EIRI-CC uses the same Core scaling parameters.

CIRCULARITY
-----------
NEETRATE and NEET decompositions are excluded from index construction.
NEETRATE may be carried into the analytic output solely for subsequent
external/convergent validation in 05_eiri_validation.py.
""".strip()

(OUTDIR / "08_EIRI_SPECIFICATION.txt").write_text(
    spec_text,
    encoding="utf-8"
)


# ============================================================
# 15. CONSOLE OUTPUT
# ============================================================

print("\n" + "=" * 72)
print("EIRI BUILD SUMMARY")
print("=" * 72)
print(summary.to_string(index=False))

print("\nCore vs strict complete-case:")
print(f"N complete cases = {len(cc_compare)}")
print(f"Pearson  = {pearson_core_cc:.6f}")
print(f"Spearman = {spearman_core_cc:.6f}")

print("\nOutput:")
print(OUTDIR)
print("\nFile principali:")
print("  EIRI_ANALYTIC_DATASET.csv")
print("  EIRI_CORE_2007_2023.csv")
print("  EIRI_EXTENDED_2011_2023.csv")
print("  03_eiri_build_summary.csv")
print("  04_eiri_annual_summary.csv")
print("  05_core_vs_complete_case.csv")
print("  08_EIRI_SPECIFICATION.txt")
