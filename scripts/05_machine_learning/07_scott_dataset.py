"""
07_scott_dataset.py
===================
Costruzione del dataset predittivo di SCOTT.

SCOTT = Social Context-Oriented Trajectory Tracker

OBIETTIVO
---------
Costruire un dataset country-year per la previsione:

    X(i,t)  ->  NEETRATE(i,t+1)

senza addestrare ancora alcun modello.

PRINCIPI METODOLOGICI
---------------------
1. Nessuna informazione futura entra nelle feature.
2. Il target è NEETRATE dell'anno successivo.
3. EIRI entra come feature strutturale, ma NON viene ricalcolato.
4. I missing NON vengono imputati qui:
   l'imputazione dovrà essere stimata separatamente dentro ciascun
   training fold della walk-forward validation.
5. Le decomposizioni della NEET rate (MNEET, FNEET, FORNEET, ecc.)
   vengono escluse dal feature set principale per evitare che SCOTT
   diventi una ricostruzione indiretta del target.
6. AROPE_OLD e AROPE_NEW sono variabili tecniche e vengono escluse.
7. YEAR e GEO vengono conservati come identificativi/metadati.
   L'eventuale encoding del paese sarà deciso nel modulo di modelling.

INPUT ATTESI
------------
Master_Panel_auto.xlsx
eiri_outputs/EIRI_ANALYTIC_DATASET.csv

OUTPUT
------
scott/data/
    SCOTT_DATASET.csv
    SCOTT_FEATURE_DIAGNOSTICS.csv
    SCOTT_MISSINGNESS_BY_FEATURE.csv
    SCOTT_MISSINGNESS_BY_YEAR.csv
    SCOTT_TARGET_DIAGNOSTICS.csv
    SCOTT_FEATURE_MANIFEST.csv
    README_SCOTT_DATASET.txt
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

SCOTT_DIR = SCRIPT_DIR.parents[1] / "outputs" / "scott"
DATA_DIR = SCOTT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

MASTER_FILE = SCRIPT_DIR.parents[1] / "data" / "Master_Panel_TEST_VALIDATO.xlsx"


if MASTER_FILE is None:
    xlsx_files = [
        p for p in SCRIPT_DIR.glob("*.xlsx")
        if not p.name.startswith("EIRI_")
    ]

    if len(xlsx_files) == 1:
        MASTER_FILE = xlsx_files[0]
    else:
        print("ERRORE: impossibile identificare automaticamente Master_Panel_auto.xlsx")
        print("XLSX presenti:")
        for f in xlsx_files:
            print(" -", f.name)
        sys.exit(1)

EIRI_FILE = (
    SCRIPT_DIR.parents[1]
    / "outputs" / "eiri" / "04_eiri_build" / "eiri_outputs"
    / "EIRI_ANALYTIC_DATASET.csv"
)

if not EIRI_FILE.exists():
    print(f"ERRORE: file EIRI non trovato: {EIRI_FILE}")
    print("Esegui prima 04_eiri_build.py.")
    sys.exit(1)

SCOTT_START = 2007
SCOTT_LAST_FEATURE_YEAR = 2022
SCOTT_LAST_TARGET_YEAR = 2023


# ============================================================
# 1. FEATURE SET
# ============================================================

# Feature strutturali contemporanee disponibili al tempo t.
# NEET-derived decompositions sono volutamente escluse.
STRUCTURAL_FEATURES = [
    "UNEMP",
    "EMP",
    "DROPOUT",
    "TERED",
    "AROPE",
    "SPEXP",
    "FAMEXP",
    "GDP",
    "GINI",
    "HOUSE",
    "HEALTH",
    "TEMP",
    "INTERNET",
    "OVQ",
    "LIFEXP",
    "INAC",
    "EDEXP",
    "SUICIDE",
    "CRIME",
    "PENSEXP",
]

# Feature EIRI.
# Usiamo EIRI_Z come feature analitica principale.
EIRI_FEATURES = [
    "EIRI_Z",
]

# Feature dinamiche create da SCOTT.
DYNAMIC_FEATURES = [
    "NEET_LAG1",
    "NEET_CHANGE_1Y",
    "EIRI_LAG1",
    "EIRI_CHANGE_1Y",
]

CURRENT_STATE_FEATURES = [
    "NEETRATE",
]

FINAL_FEATURES = (
    CURRENT_STATE_FEATURES
    + STRUCTURAL_FEATURES
    + EIRI_FEATURES
    + DYNAMIC_FEATURES
)

EXCLUDED_NEET_DERIVED = [
    "FORNEET",
    "NATNEET",
    "FORGAP",
    "MNEET",
    "FNEET",
    "GGAP",
]

EXCLUDED_TECHNICAL = [
    "AROPE_OLD",
    "AROPE_NEW",
]


# ============================================================
# 2. LOAD MASTER PANEL
# ============================================================

xls = pd.ExcelFile(MASTER_FILE)
sheet = "Panel" if "Panel" in xls.sheet_names else xls.sheet_names[0]

panel = pd.read_excel(
    MASTER_FILE,
    sheet_name=sheet
)

required_master = (
    ["GEO", "YEAR", "NEETRATE"]
    + STRUCTURAL_FEATURES
)

missing_master = [
    c for c in required_master
    if c not in panel.columns
]

if missing_master:
    raise KeyError(
        "Colonne richieste mancanti dal Master Panel:\n"
        + "\n".join(missing_master)
    )

panel["YEAR"] = pd.to_numeric(
    panel["YEAR"],
    errors="coerce"
)

panel = panel.sort_values(
    ["GEO", "YEAR"]
).reset_index(drop=True)

print("=" * 76)
print("SCOTT DATASET BUILD")
print("=" * 76)
print(f"Master panel: {MASTER_FILE.name}")
print(f"Shape: {panel.shape}")
print(f"Countries: {panel['GEO'].nunique()}")
print(
    f"Period: {int(panel['YEAR'].min())}-"
    f"{int(panel['YEAR'].max())}"
)


# ============================================================
# 3. LOAD AND MERGE EIRI
# ============================================================

eiri = pd.read_csv(
    EIRI_FILE,
    encoding="utf-8-sig"
)

eiri["YEAR"] = pd.to_numeric(
    eiri["YEAR"],
    errors="coerce"
)

eiri_required = [
    "GEO",
    "YEAR",
    "EIRI_Z",
]

missing_eiri = [
    c for c in eiri_required
    if c not in eiri.columns
]

if missing_eiri:
    raise KeyError(
        "Colonne richieste mancanti nel dataset EIRI:\n"
        + "\n".join(missing_eiri)
    )

# Manteniamo una sola copia delle variabili necessarie.
eiri_merge = eiri[
    ["GEO", "YEAR", "EIRI_Z"]
].copy()

df = panel.merge(
    eiri_merge,
    on=["GEO", "YEAR"],
    how="left",
    validate="one_to_one"
)

print(
    f"EIRI disponibili dopo merge: "
    f"{df['EIRI_Z'].notna().sum()}/{len(df)}"
)


# ============================================================
# 4. TARGET t+1
# ============================================================

# Creiamo target e anno target all'interno di ciascun paese.
df["TARGET_NEETRATE_T1"] = (
    df.groupby("GEO")["NEETRATE"]
      .shift(-1)
)

df["TARGET_YEAR"] = (
    df.groupby("GEO")["YEAR"]
      .shift(-1)
)

# Verifica anti-leakage / continuità temporale:
# usiamo il target soltanto se proviene esattamente dall'anno t+1.
df["TARGET_CONSECUTIVE"] = (
    df["TARGET_YEAR"] == df["YEAR"] + 1
)

df.loc[
    ~df["TARGET_CONSECUTIVE"],
    "TARGET_NEETRATE_T1"
] = np.nan


# ============================================================
# 5. DYNAMIC FEATURES
# ============================================================

# NEET lag t-1.
df["NEET_LAG1"] = (
    df.groupby("GEO")["NEETRATE"]
      .shift(1)
)

# Delta contemporaneo rispetto all'anno precedente:
# utilizza esclusivamente informazione disponibile a t.
df["NEET_CHANGE_1Y"] = (
    df["NEETRATE"] - df["NEET_LAG1"]
)

# EIRI lag.
df["EIRI_LAG1"] = (
    df.groupby("GEO")["EIRI_Z"]
      .shift(1)
)

df["EIRI_CHANGE_1Y"] = (
    df["EIRI_Z"] - df["EIRI_LAG1"]
)


# ============================================================
# 6. RESTRICT TO SCOTT FORECAST FRAME
# ============================================================

# Feature years 2007-2022, target years 2008-2023.
scott = df.loc[
    df["YEAR"].between(
        SCOTT_START,
        SCOTT_LAST_FEATURE_YEAR
    )
].copy()

# Manteniamo solo osservazioni con target t+1 effettivamente disponibile.
scott = scott.loc[
    scott["TARGET_NEETRATE_T1"].notna()
].copy()

print("\n" + "=" * 76)
print("SCOTT FORECAST FRAME")
print("=" * 76)
print(f"Feature years: {SCOTT_START}-{SCOTT_LAST_FEATURE_YEAR}")
print(f"Target years: {SCOTT_START + 1}-{SCOTT_LAST_TARGET_YEAR}")
print(f"Country-years: {len(scott)}")
print(f"Countries: {scott['GEO'].nunique()}")
print(
    f"Target available: "
    f"{scott['TARGET_NEETRATE_T1'].notna().sum()}"
)


# ============================================================
# 7. LEAKAGE CHECKS
# ============================================================

# Nessuna feature deve contenere T1 / TARGET nel nome.
for feature in FINAL_FEATURES:
    if "T1" in feature.upper() or "TARGET" in feature.upper():
        raise ValueError(
            f"Potential leakage feature detected: {feature}"
        )

# Il target year deve essere esattamente YEAR+1.
bad_target_year = scott.loc[
    scott["TARGET_YEAR"] != scott["YEAR"] + 1
]

if len(bad_target_year) > 0:
    raise ValueError(
        "Errore di leakage/shift: alcuni target non appartengono a YEAR+1."
    )

# Le decomposizioni NEET non devono essere nel feature set.
bad_neet_features = set(FINAL_FEATURES).intersection(
    EXCLUDED_NEET_DERIVED
)

if bad_neet_features:
    raise ValueError(
        "NEET-derived variables presenti nelle feature SCOTT: "
        + ", ".join(sorted(bad_neet_features))
    )

# Variabili tecniche AROPE non devono entrare.
bad_technical = set(FINAL_FEATURES).intersection(
    EXCLUDED_TECHNICAL
)

if bad_technical:
    raise ValueError(
        "Variabili tecniche presenti nelle feature SCOTT: "
        + ", ".join(sorted(bad_technical))
    )

print("Leakage checks: PASSED")


# ============================================================
# 8. FEATURE MANIFEST
# ============================================================

manifest_rows = []

for feature in FINAL_FEATURES:
    if feature == "NEETRATE":
        group = "current_state"
        description = "NEET rate observed at time t"
    elif feature in STRUCTURAL_FEATURES:
        group = "structural"
        description = "Socioeconomic indicator observed at time t"
    elif feature in EIRI_FEATURES:
        group = "EIRI"
        description = "Structural vulnerability index observed at time t"
    elif feature in DYNAMIC_FEATURES:
        group = "dynamic"
        description = "Lag/change feature using information available by time t"
    else:
        group = "other"
        description = ""

    manifest_rows.append({
        "feature": feature,
        "group": group,
        "used_in_main_SCOTT": True,
        "description": description,
    })

# Documentiamo anche le esclusioni.
for feature in EXCLUDED_NEET_DERIVED:
    if feature in panel.columns:
        manifest_rows.append({
            "feature": feature,
            "group": "excluded_NEET_derived",
            "used_in_main_SCOTT": False,
            "description": (
                "Excluded to avoid near-direct reconstruction "
                "of the NEET target."
            ),
        })

for feature in EXCLUDED_TECHNICAL:
    if feature in panel.columns:
        manifest_rows.append({
            "feature": feature,
            "group": "excluded_technical",
            "used_in_main_SCOTT": False,
            "description": (
                "Technical harmonization variable; not an analytical feature."
            ),
        })

manifest = pd.DataFrame(manifest_rows)

manifest.to_csv(
    DATA_DIR / "SCOTT_FEATURE_MANIFEST.csv",
    index=False
)


# ============================================================
# 9. FEATURE MISSINGNESS
# ============================================================

missing_rows = []

for feature in FINAL_FEATURES:
    n_missing = int(scott[feature].isna().sum())
    n_available = int(scott[feature].notna().sum())

    missing_rows.append({
        "feature": feature,
        "n_available": n_available,
        "n_missing": n_missing,
        "coverage_pct": (
            n_available / len(scott) * 100
            if len(scott)
            else np.nan
        ),
    })

missingness = pd.DataFrame(
    missing_rows
).sort_values(
    "coverage_pct",
    ascending=True
)

missingness.to_csv(
    DATA_DIR / "SCOTT_MISSINGNESS_BY_FEATURE.csv",
    index=False
)


# ============================================================
# 10. MISSINGNESS BY FEATURE YEAR
# ============================================================

year_rows = []

for year, g in scott.groupby("YEAR"):
    feature_cells = len(g) * len(FINAL_FEATURES)
    available_cells = int(
        g[FINAL_FEATURES]
        .notna()
        .sum()
        .sum()
    )

    year_rows.append({
        "YEAR": int(year),
        "N": len(g),
        "countries": g["GEO"].nunique(),
        "feature_cell_coverage_pct": (
            available_cells / feature_cells * 100
            if feature_cells
            else np.nan
        ),
        "complete_feature_rows_n": int(
            g[FINAL_FEATURES]
            .notna()
            .all(axis=1)
            .sum()
        ),
        "complete_feature_rows_pct": (
            g[FINAL_FEATURES]
            .notna()
            .all(axis=1)
            .mean() * 100
        ),
    })

missing_by_year = pd.DataFrame(year_rows)

missing_by_year.to_csv(
    DATA_DIR / "SCOTT_MISSINGNESS_BY_YEAR.csv",
    index=False
)


# ============================================================
# 11. TARGET DIAGNOSTICS
# ============================================================

target_diag = (
    scott["TARGET_NEETRATE_T1"]
    .describe()
    .rename("value")
    .reset_index()
    .rename(columns={"index": "statistic"})
)

target_diag.to_csv(
    DATA_DIR / "SCOTT_TARGET_DIAGNOSTICS.csv",
    index=False
)

target_by_year = (
    scott.groupby("TARGET_YEAR")["TARGET_NEETRATE_T1"]
    .agg(
        N="count",
        mean="mean",
        median="median",
        sd="std",
        min="min",
        max="max",
    )
    .reset_index()
)

target_by_year.to_csv(
    DATA_DIR / "SCOTT_TARGET_BY_YEAR.csv",
    index=False
)


# ============================================================
# 12. FEATURE DIAGNOSTICS
# ============================================================

diag_rows = []

for feature in FINAL_FEATURES:
    series = pd.to_numeric(
        scott[feature],
        errors="coerce"
    )

    diag_rows.append({
        "feature": feature,
        "N": int(series.notna().sum()),
        "missing": int(series.isna().sum()),
        "coverage_pct": series.notna().mean() * 100,
        "mean": series.mean(),
        "sd": series.std(),
        "min": series.min(),
        "median": series.median(),
        "max": series.max(),
        "corr_with_target": series.corr(
            scott["TARGET_NEETRATE_T1"]
        ),
    })

feature_diag = pd.DataFrame(diag_rows)

feature_diag.to_csv(
    DATA_DIR / "SCOTT_FEATURE_DIAGNOSTICS.csv",
    index=False
)


# ============================================================
# 13. WALK-FORWARD FOLD MANIFEST
# ============================================================

# Non eseguiamo ancora la CV.
# Creiamo solo il protocollo che i moduli successivi dovranno seguire.
#
# Per avere uno storico iniziale ragionevole, iniziamo a testare
# dal target year 2013.
FIRST_TEST_TARGET_YEAR = 2013

fold_rows = []

for test_target_year in range(
    FIRST_TEST_TARGET_YEAR,
    SCOTT_LAST_TARGET_YEAR + 1
):
    test_feature_year = test_target_year - 1

    train = scott.loc[
        scott["TARGET_YEAR"] < test_target_year
    ]

    test = scott.loc[
        scott["TARGET_YEAR"] == test_target_year
    ]

    fold_rows.append({
        "test_target_year": test_target_year,
        "test_feature_year": test_feature_year,
        "train_target_year_min": (
            int(train["TARGET_YEAR"].min())
            if len(train)
            else np.nan
        ),
        "train_target_year_max": (
            int(train["TARGET_YEAR"].max())
            if len(train)
            else np.nan
        ),
        "N_train": len(train),
        "N_test": len(test),
        "countries_test": test["GEO"].nunique(),
    })

fold_manifest = pd.DataFrame(fold_rows)

fold_manifest.to_csv(
    DATA_DIR / "SCOTT_WALK_FORWARD_FOLDS.csv",
    index=False
)


# ============================================================
# 14. MODEL-READY OUTPUT
# ============================================================

output_cols = (
    [
        "GEO",
        "YEAR",
        "TARGET_YEAR",
        "TARGET_NEETRATE_T1",
    ]
    + FINAL_FEATURES
)

scott_out = scott[
    output_cols
].copy()

# Evitiamo duplicazione se NEETRATE compare sia metadata che feature:
scott_out = scott_out.loc[
    :,
    ~scott_out.columns.duplicated()
]

scott_out.to_csv(
    DATA_DIR / "SCOTT_DATASET.csv",
    index=False,
    encoding="utf-8-sig"
)

try:
    scott_out.to_excel(
        DATA_DIR / "SCOTT_DATASET.xlsx",
        index=False
    )
except Exception as exc:
    print(
        f"Avviso: export Excel non riuscito: {exc}"
    )


# ============================================================
# 15. BASIC FIGURES
# ============================================================

# Coverage by feature
plot_cov = missingness.sort_values(
    "coverage_pct"
)

fig, ax = plt.subplots(figsize=(9, 8))

ax.barh(
    plot_cov["feature"],
    plot_cov["coverage_pct"]
)

ax.set_xlim(0, 100)
ax.set_xlabel("Coverage (%)")
ax.set_ylabel("Feature")
ax.set_title("SCOTT feature coverage")
ax.grid(axis="x", alpha=.2)

fig.tight_layout()
fig.savefig(
    DATA_DIR / "SCOTT_feature_coverage.png",
    dpi=300,
    bbox_inches="tight"
)
fig.savefig(
    DATA_DIR / "SCOTT_feature_coverage.pdf",
    bbox_inches="tight"
)
plt.close(fig)

# Target trend
fig, ax = plt.subplots(figsize=(10, 5.5))

ax.plot(
    target_by_year["TARGET_YEAR"],
    target_by_year["mean"],
    marker="o",
    label="Mean"
)

ax.plot(
    target_by_year["TARGET_YEAR"],
    target_by_year["median"],
    marker="o",
    label="Median"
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

ax.set_xlabel("Forecast target year")
ax.set_ylabel("NEETRATE")
ax.set_title("SCOTT target distribution over time")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=.2)

fig.tight_layout()
fig.savefig(
    DATA_DIR / "SCOTT_target_over_time.png",
    dpi=300,
    bbox_inches="tight"
)
fig.savefig(
    DATA_DIR / "SCOTT_target_over_time.pdf",
    bbox_inches="tight"
)
plt.close(fig)


# ============================================================
# 16. README
# ============================================================

readme = f"""
SCOTT DATASET v1.0
==================

FORECASTING TASK
----------------
Predict:
    NEETRATE(i,t+1)

using only information available at time t.

FEATURE YEARS
-------------
{SCOTT_START}-{SCOTT_LAST_FEATURE_YEAR}

TARGET YEARS
------------
{SCOTT_START + 1}-{SCOTT_LAST_TARGET_YEAR}

FEATURE GROUPS
--------------
Current state:
    NEETRATE(t)

Structural:
    {", ".join(STRUCTURAL_FEATURES)}

EIRI:
    EIRI_Z(t)

Dynamic:
    NEET_LAG1
    NEET_CHANGE_1Y
    EIRI_LAG1
    EIRI_CHANGE_1Y

EXCLUSIONS
----------
NEET decompositions:
    {", ".join(EXCLUDED_NEET_DERIVED)}

Technical AROPE variables:
    {", ".join(EXCLUDED_TECHNICAL)}

RATIONALE
---------
The NEET decomposition variables are not used in the main SCOTT model
because they are alternative decompositions of the target construct and
would make the prediction task unnecessarily close to a reconstruction
of NEETRATE itself.

MISSING DATA
------------
No imputation is performed in this script.

All preprocessing parameters, including imputation and scaling for models
that require them, must be fitted on each training fold only.

VALIDATION
----------
Walk-forward / expanding-window validation.

The fold manifest starts testing at target year:
    {FIRST_TEST_TARGET_YEAR}

No random train/test split should be used for the final results.

NEXT
----
08_scott_baselines.py

Benchmark hierarchy:
    1. Naive persistence
    2. Ridge
    3. Random Forest

Then:
    09_scott_xgboost.py
    10_scott_explain.py
    Qwen/Ollama integration
    Streamlit mini-app
""".strip()

(DATA_DIR / "README_SCOTT_DATASET.txt").write_text(
    readme,
    encoding="utf-8"
)


# ============================================================
# 17. CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 76)
print("SCOTT DATASET SUMMARY")
print("=" * 76)

print(f"Rows: {len(scott_out)}")
print(f"Countries: {scott_out['GEO'].nunique()}")
print(
    f"Feature years: "
    f"{int(scott_out['YEAR'].min())}-"
    f"{int(scott_out['YEAR'].max())}"
)
print(
    f"Target years: "
    f"{int(scott_out['TARGET_YEAR'].min())}-"
    f"{int(scott_out['TARGET_YEAR'].max())}"
)
print(f"Features: {len(FINAL_FEATURES)}")

print("\nLowest feature coverage:")
print(
    missingness.head(10).to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

print("\nHighest correlations with target (absolute):")
temp_diag = feature_diag.dropna(
    subset=["corr_with_target"]
).copy()

temp_diag["abs_corr"] = temp_diag[
    "corr_with_target"
].abs()

print(
    temp_diag.sort_values(
        "abs_corr",
        ascending=False
    )[
        [
            "feature",
            "coverage_pct",
            "corr_with_target"
        ]
    ].head(10).to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\nWalk-forward folds:")
print(
    fold_manifest.to_string(
        index=False
    )
)

print("\nOutput:")
print(DATA_DIR)

