"""
03_eiri_diagnostics.py
Diagnostica preliminare per la progettazione dell'EIRI.

Obiettivo
---------
NON costruisce ancora l'indice.
Serve a decidere in modo trasparente e riproducibile quali indicatori
possono entrare nell'EIRI-Core, nell'EIRI-Extended o nelle robustness analyses.

Output principali
-----------------
- coverage_by_indicator.csv
- coverage_by_year.csv
- coverage_by_country.csv
- candidate_diagnostics.csv
- correlation_matrix.csv
- high_correlations.csv
- eiri_design_matrix.csv
- grafici di missingness/copertura/correlazione

Nota metodologica
-----------------
Il VIF NON viene usato come criterio di esclusione dall'indice composito.
Qui controlliamo invece:
1. rilevanza concettuale;
2. copertura;
3. stabilità geografico-temporale;
4. ridondanza/double counting;
5. direzione interpretabile;
6. assenza di circolarità rispetto a NEETRATE.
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
OUTDIR = SCRIPT_DIR.parents[1] / "outputs" / "eiri" / "03_eiri_diagnostics" / "eiri_diagnostics"
OUTDIR.mkdir(exist_ok=True)

# Cerca automaticamente il master panel
FILE = SCRIPT_DIR.parents[1] / "data" / "Master_Panel_TEST_VALIDATO.xlsx"
if not FILE.is_file():
    raise FileNotFoundError(FILE)

print(f"Dataset utilizzato: {FILE.name}")

# ============================================================
# 1. ARCHITETTURA CONCETTUALE PRELIMINARE
# ============================================================

# direction:
# +1 = valori maggiori -> maggiore vulnerabilità
# -1 = valori maggiori -> minore vulnerabilità
#  0 = segno ancora da decidere / indicatore da valutare

DESIGN = {
    # LABOUR MARKET
    "UNEMP":    ("Labour-market exclusion", +1, "CORE_CANDIDATE",
                 "Disoccupazione; indicatore direttamente pertinente all'esclusione dal mercato del lavoro."),
    "EMP":      ("Labour-market exclusion", -1, "REVIEW",
                 "Occupazione; potenziale forte ridondanza con UNEMP/INAC."),
    "INAC":     ("Labour-market exclusion", +1, "CORE_CANDIDATE",
                 "Inattività; distinta dalla sola disoccupazione."),
    "OVQ":      ("Labour-market exclusion", +1, "CORE_CANDIDATE",
                 "Mismatch/overqualification; misura qualità dell'inserimento occupazionale."),

    # EDUCATION
    "DROPOUT":  ("Education & human capital", +1, "CORE_CANDIDATE",
                 "Abbandono scolastico; fattore di vulnerabilità giovanile."),
    "TERED":    ("Education & human capital", -1, "CORE_CANDIDATE",
                 "Istruzione terziaria; proxy di capitale umano."),
    "EDEXP":    ("Education & human capital", -1, "REVIEW",
                 "Spesa per istruzione; indicatore di contesto/input, da distinguere dagli outcome."),

    # MATERIAL DEPRIVATION
    "AROPE":    ("Material deprivation & inequality", +1, "CORE_CANDIDATE",
                 "Rischio di povertà o esclusione sociale."),
    "HOUSE":    ("Material deprivation & inequality", +1, "CORE_CANDIDATE",
                 "Housing cost overburden / pressione abitativa."),
    "GINI":     ("Material deprivation & inequality", +1, "CORE_CANDIDATE",
                 "Disuguaglianza nella distribuzione del reddito."),
    "GDP":      ("Material deprivation & inequality", -1, "CORE_CANDIDATE",
                 "Risorse economiche aggregate; da verificare per ridondanza con altri indicatori."),

    # WELFARE / OPPORTUNITIES
    "FAMEXP":   ("Social protection & opportunities", -1, "CORE_CANDIDATE",
                 "Spesa/protezione per famiglie; sostegno istituzionale."),
    "SPEXP":    ("Social protection & opportunities", -1, "REVIEW",
                 "Spesa sociale generale; possibile sovrapposizione con componenti specifiche."),
    "PENSEXP":  ("Social protection & opportunities", 0, "ROBUSTNESS",
                 "Segno teorico ambiguo per la vulnerabilità giovanile; non Core senza giustificazione."),
    "INTERNET": ("Social protection & opportunities", -1, "CORE_CANDIDATE",
                 "Inclusione/accesso digitale."),

    # HEALTH / SOCIAL DISTRESS
    "HEALTH":   ("Health & social distress", 0, "REVIEW",
                 "Definizione e direzione da verificare prima dell'inclusione."),
    "LIFEXP":   ("Health & social distress", -1, "ROBUSTNESS",
                 "Indicatore strutturale di salute, ma poco youth-specific."),
    "SUICIDE":  ("Health & social distress", +1, "EXTENDED_CANDIDATE",
                 "Indicatore di distress; rilevante ma con possibile copertura limitata."),
    "CRIME":    ("Health & social distress", +1, "EXTENDED_CANDIDATE",
                 "Contesto sociale; rilevante ma con possibile copertura limitata."),

    # EXTERNAL ENVIRONMENT
    "TEMP":     ("External environment", 0, "ROBUSTNESS",
                 "Shock/clima; relazione con vulnerabilità non sufficientemente unidirezionale per il Core."),
}

# Variabili che NON devono entrare nell'EIRI principale:
# servono come outcome, validazione o decomposizioni del fenomeno NEET.
EXCLUDE_CIRCULAR = {
    "NEETRATE": "Outcome principale per la validazione esterna/convergente dell'EIRI.",
    "FORNEET": "Decomposizione/variante del fenomeno NEET: rischio di circolarità.",
    "NATNEET": "Decomposizione/variante del fenomeno NEET: rischio di circolarità.",
    "FORGAP": "Gap costruito da misure NEET: rischio di circolarità.",
    "MNEET": "Decomposizione NEET per sesso: rischio di circolarità.",
    "FNEET": "Decomposizione NEET per sesso: rischio di circolarità.",
    "GGAP": "Gap costruito da misure NEET: rischio di circolarità.",
}

TECHNICAL = {
    "AROPE_OLD": "Variabile tecnica di armonizzazione.",
    "AROPE_NEW": "Variabile tecnica di armonizzazione.",
}

# Soglie DIAGNOSTICHE, non regole automatiche di esclusione.
HIGH_CORR = 0.80
CORE_COVERAGE_GUIDE = 0.85
EXTENDED_COVERAGE_GUIDE = 0.60

# ============================================================
# 2. LETTURA DATI
# ============================================================

xls = pd.ExcelFile(FILE)
sheet = "Panel" if "Panel" in xls.sheet_names else xls.sheet_names[0]
df = pd.read_excel(FILE, sheet_name=sheet)

if "GEO" not in df.columns or "YEAR" not in df.columns:
    raise KeyError("Il dataset deve contenere GEO e YEAR.")

df["YEAR"] = pd.to_numeric(df["YEAR"], errors="coerce")

print("\n" + "=" * 72)
print("MASTER PANEL")
print("=" * 72)
print(f"Foglio: {sheet}")
print(f"Osservazioni: {len(df)}")
print(f"Paesi: {df['GEO'].nunique()}")
print(f"Periodo: {int(df['YEAR'].min())}-{int(df['YEAR'].max())}")
print(f"Colonne: {len(df.columns)}")

# ============================================================
# 3. INVENTARIO COMPLETO
# ============================================================

rows = []
for col in df.columns:
    if col in ("GEO", "YEAR"):
        role = "IDENTIFIER"
        reason = ""
    elif col in EXCLUDE_CIRCULAR:
        role = "VALIDATION_EXCLUDE"
        reason = EXCLUDE_CIRCULAR[col]
    elif col in TECHNICAL:
        role = "TECHNICAL_EXCLUDE"
        reason = TECHNICAL[col]
    elif col in DESIGN:
        role = DESIGN[col][2]
        reason = DESIGN[col][3]
    else:
        role = "UNCLASSIFIED"
        reason = "Da classificare manualmente."

    rows.append({
        "indicator": col,
        "role_initial": role,
        "reason_initial": reason
    })

inventory = pd.DataFrame(rows)
inventory.to_csv(OUTDIR / "00_variable_inventory.csv", index=False)

# ============================================================
# 4. COPERTURA COMPLESSIVA
# ============================================================

candidate_vars = [v for v in DESIGN if v in df.columns]

coverage_rows = []
for v in candidate_vars:
    n = df[v].notna().sum()
    coverage = n / len(df)

    available = df.loc[df[v].notna(), ["GEO", "YEAR"]]

    coverage_rows.append({
        "indicator": v,
        "n_nonmissing": n,
        "n_missing": len(df) - n,
        "coverage_pct": coverage * 100,
        "countries_with_data": available["GEO"].nunique(),
        "first_year": available["YEAR"].min() if len(available) else np.nan,
        "last_year": available["YEAR"].max() if len(available) else np.nan,
    })

coverage = pd.DataFrame(coverage_rows).sort_values(
    "coverage_pct", ascending=False
)
coverage.to_csv(OUTDIR / "01_coverage_by_indicator.csv", index=False)

print("\n" + "=" * 72)
print("COVERAGE BY INDICATOR")
print("=" * 72)
print(coverage.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# ============================================================
# 5. COPERTURA PER ANNO
# ============================================================

year_cov = (
    df.groupby("YEAR")[candidate_vars]
      .agg(lambda x: x.notna().mean() * 100)
      .reset_index()
)

year_cov.to_csv(OUTDIR / "02_coverage_by_year.csv", index=False)

# ============================================================
# 6. COPERTURA PER PAESE
# ============================================================

country_cov = (
    df.groupby("GEO")[candidate_vars]
      .agg(lambda x: x.notna().mean() * 100)
      .reset_index()
)

country_cov.to_csv(OUTDIR / "03_coverage_by_country.csv", index=False)

# ============================================================
# 7. STATISTICHE DESCRITTIVE
# ============================================================

desc = df[candidate_vars].describe().T
desc["missing"] = df[candidate_vars].isna().sum()
desc["coverage_pct"] = df[candidate_vars].notna().mean() * 100
desc.to_csv(OUTDIR / "04_descriptive_statistics.csv")

# ============================================================
# 8. CORRELAZIONI E DOUBLE COUNTING
# ============================================================

corr = df[candidate_vars].corr()
corr.to_csv(OUTDIR / "05_correlation_matrix.csv")

high_pairs = []
for i, v1 in enumerate(candidate_vars):
    for j in range(i + 1, len(candidate_vars)):
        v2 = candidate_vars[j]
        r = corr.loc[v1, v2]

        if pd.notna(r) and abs(r) >= HIGH_CORR:
            same_pillar = DESIGN[v1][0] == DESIGN[v2][0]

            high_pairs.append({
                "indicator_1": v1,
                "indicator_2": v2,
                "correlation": r,
                "abs_correlation": abs(r),
                "same_pillar": same_pillar,
                "pillar_1": DESIGN[v1][0],
                "pillar_2": DESIGN[v2][0],
                "diagnostic_note": (
                    "Potential within-pillar double counting"
                    if same_pillar
                    else "Potential cross-pillar redundancy"
                ),
            })

high_corr = pd.DataFrame(high_pairs)

if not high_corr.empty:
    high_corr = high_corr.sort_values("abs_correlation", ascending=False)

high_corr.to_csv(OUTDIR / "06_high_correlations.csv", index=False)

print("\n" + "=" * 72)
print(f"HIGH CORRELATIONS |r| >= {HIGH_CORR:.2f}")
print("=" * 72)

if high_corr.empty:
    print("Nessuna coppia sopra soglia.")
else:
    print(
        high_corr[
            ["indicator_1", "indicator_2", "correlation",
             "same_pillar", "diagnostic_note"]
        ].to_string(index=False, float_format=lambda x: f"{x:.3f}")
    )

# ============================================================
# 9. STABILITÀ DELLA COPERTURA NEL TEMPO
# ============================================================

stability_rows = []

for v in candidate_vars:
    by_year = df.groupby("YEAR")[v].apply(lambda x: x.notna().mean())

    stability_rows.append({
        "indicator": v,
        "min_annual_coverage_pct": by_year.min() * 100,
        "mean_annual_coverage_pct": by_year.mean() * 100,
        "max_annual_coverage_pct": by_year.max() * 100,
        "sd_annual_coverage_pct": by_year.std() * 100,
        "years_below_80pct": int((by_year < .80).sum()),
        "years_zero_coverage": int((by_year == 0).sum()),
    })

stability = pd.DataFrame(stability_rows)
stability.to_csv(OUTDIR / "07_temporal_coverage_stability.csv", index=False)

# ============================================================
# 10. MATRICE DI PROGETTAZIONE EIRI
# ============================================================

design_rows = []

coverage_map = coverage.set_index("indicator")["coverage_pct"].to_dict()

for v, (pillar, direction, initial_role, rationale) in DESIGN.items():
    if v not in df.columns:
        continue

    cov = coverage_map[v]

    if cov >= CORE_COVERAGE_GUIDE * 100:
        coverage_class = "HIGH"
    elif cov >= EXTENDED_COVERAGE_GUIDE * 100:
        coverage_class = "MEDIUM"
    else:
        coverage_class = "LOW"

    # Conta le correlazioni elevate che coinvolgono l'indicatore
    if high_corr.empty:
        n_high_corr = 0
    else:
        n_high_corr = int(
            ((high_corr["indicator_1"] == v) |
             (high_corr["indicator_2"] == v)).sum()
        )

    if initial_role == "CORE_CANDIDATE" and coverage_class == "HIGH":
        empirical_flag = "ELIGIBLE_FOR_CORE_REVIEW"
    elif initial_role == "CORE_CANDIDATE":
        empirical_flag = "CHECK_COVERAGE_BEFORE_CORE"
    elif initial_role == "EXTENDED_CANDIDATE":
        empirical_flag = "ELIGIBLE_FOR_EXTENDED_REVIEW"
    else:
        empirical_flag = "REVIEW"

    design_rows.append({
        "indicator": v,
        "pillar": pillar,
        "risk_direction": direction,
        "initial_role": initial_role,
        "coverage_pct": cov,
        "coverage_class": coverage_class,
        "n_high_corr_pairs": n_high_corr,
        "empirical_flag": empirical_flag,
        "rationale": rationale,
        "final_decision": "",       # da congelare DOPO la diagnostica
        "final_notes": "",
    })

design_df = pd.DataFrame(design_rows)
design_df.to_csv(OUTDIR / "08_eiri_design_matrix.csv", index=False)

# ============================================================
# 11. GRAFICO COPERTURA INDICATORI
# ============================================================

plot_cov = coverage.sort_values("coverage_pct")

fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(plot_cov["indicator"], plot_cov["coverage_pct"])
ax.axvline(85, linestyle="--", linewidth=1)
ax.axvline(60, linestyle=":", linewidth=1)
ax.set_xlim(0, 100)
ax.set_xlabel("Coverage (%)")
ax.set_ylabel("Indicator")
ax.set_title("EIRI candidate indicators – data coverage")
ax.grid(axis="x", alpha=.2)

fig.tight_layout()
fig.savefig(OUTDIR / "09_indicator_coverage.png", dpi=300, bbox_inches="tight")
fig.savefig(OUTDIR / "09_indicator_coverage.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================
# 12. HEATMAP CORRELAZIONI
# ============================================================

fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")

ax.set_xticks(np.arange(len(candidate_vars)))
ax.set_xticklabels(candidate_vars, rotation=90)
ax.set_yticks(np.arange(len(candidate_vars)))
ax.set_yticklabels(candidate_vars)

for i in range(len(candidate_vars)):
    for j in range(len(candidate_vars)):
        r = corr.iloc[i, j]
        if pd.notna(r) and (i == j or abs(r) >= .50):
            ax.text(
                j, i, f"{r:.2f}",
                ha="center", va="center",
                fontsize=7,
                fontweight="bold" if abs(r) >= HIGH_CORR and i != j else "normal"
            )

cbar = fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
cbar.set_label("Pearson correlation")

ax.set_title("EIRI candidate indicators – correlation matrix")
fig.tight_layout()
fig.savefig(OUTDIR / "10_correlation_heatmap.png", dpi=300, bbox_inches="tight")
fig.savefig(OUTDIR / "10_correlation_heatmap.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================
# 13. COPERTURA TEMPORALE - HEATMAP
# ============================================================

yc = year_cov.set_index("YEAR").T

fig, ax = plt.subplots(figsize=(13, 8))
im = ax.imshow(yc.to_numpy(), aspect="auto", vmin=0, vmax=100, cmap="viridis")

ax.set_xticks(np.arange(len(yc.columns)))
ax.set_xticklabels([int(x) for x in yc.columns], rotation=90)
ax.set_yticks(np.arange(len(yc.index)))
ax.set_yticklabels(yc.index)

cbar = fig.colorbar(im, ax=ax, fraction=.025, pad=.02)
cbar.set_label("Coverage (%)")

ax.set_xlabel("Year")
ax.set_ylabel("Indicator")
ax.set_title("EIRI candidate indicators – temporal data coverage")

fig.tight_layout()
fig.savefig(OUTDIR / "11_temporal_coverage_heatmap.png", dpi=300, bbox_inches="tight")
fig.savefig(OUTDIR / "11_temporal_coverage_heatmap.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================
# 14. REPORT TESTUALE
# ============================================================

report = []
report.append("EIRI DIAGNOSTICS – PRELIMINARY REPORT")
report.append("=" * 60)
report.append(f"Dataset: {FILE.name}")
report.append(f"N observations: {len(df)}")
report.append(f"Countries: {df['GEO'].nunique()}")
report.append(f"Period: {int(df.YEAR.min())}-{int(df.YEAR.max())}")
report.append("")
report.append("IMPORTANT:")
report.append("No variable is automatically included/excluded solely on the basis")
report.append("of coverage or correlation. These are diagnostics supporting a")
report.append("theory-driven final design decision.")
report.append("")
report.append("Circularity exclusions:")
for k, v in EXCLUDE_CIRCULAR.items():
    if k in df.columns:
        report.append(f"- {k}: {v}")
report.append("")
report.append(f"High-correlation diagnostic threshold: |r| >= {HIGH_CORR:.2f}")
report.append(f"Indicative high-coverage threshold: >= {CORE_COVERAGE_GUIDE*100:.0f}%")
report.append(f"Indicative medium-coverage threshold: >= {EXTENDED_COVERAGE_GUIDE*100:.0f}%")
report.append("")
report.append("NEXT STEP:")
report.append("Review 08_eiri_design_matrix.csv and freeze:")
report.append("- final indicator set;")
report.append("- pillar membership;")
report.append("- risk direction;")
report.append("- Core vs Extended vs Robustness status.")
report.append("")
report.append("Only after this freeze should 04_eiri_build.py be written.")

(OUTDIR / "12_README_DIAGNOSTICS.txt").write_text(
    "\n".join(report), encoding="utf-8"
)

# ============================================================
# 15. CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("PRELIMINARY EIRI DESIGN MATRIX")
print("=" * 72)

print(
    design_df[
        [
            "indicator", "pillar", "risk_direction",
            "initial_role", "coverage_pct",
            "n_high_corr_pairs", "empirical_flag"
        ]
    ].to_string(index=False, float_format=lambda x: f"{x:.2f}")
)

print("\n" + "=" * 72)
print("DIAGNOSTICS COMPLETED")
print("=" * 72)
print(f"Output directory: {OUTDIR}")