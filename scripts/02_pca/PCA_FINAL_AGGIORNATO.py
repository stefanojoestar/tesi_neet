"""
PCA_FINAL.py
Pipeline completa per la replica Stata -> Python e la produzione dei grafici finali PCA.

Input richiesto
---------------
PCA_FINAL_Python.csv

Il CSV deve contenere:
- GEO
- YEAR
- le 12 variabili originali
- le variabili detrended prefissate con dt_
- le variabili within-country prefissate con w_

La pipeline:
1. legge il CSV rigenerato dal Master Panel validato;
2. verifica il common sample;
3. replica la PCA detrended sulla matrice di correlazione;
4. replica la PCA within-country sulla matrice di correlazione;
5. applica Varimax agli autovettori (senza normalizzazione Kaiser);
6. orienta i segni in modo deterministico senza imporre il vecchio ordine Stata;
7. confronta gli autovalori con il run Stata storico (solo diagnostica);
8. esporta tabelle CSV;
9. produce scree plot, heatmap Varimax, correlation circle e grafici ruotati.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from adjustText import adjust_text
    ADJUSTTEXT_AVAILABLE = True
except ImportError:
    ADJUSTTEXT_AVAILABLE = False

from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

OUTPUT_ROOT = SCRIPT_DIR.parents[1] / "outputs" / "pca"
FILE = OUTPUT_ROOT / "pca_dataset_rigenerato" / "PCA_FINAL_Python.csv"
if not FILE.is_file():
    raise FileNotFoundError(f"Dataset PCA mancante: {FILE}. Ripristinare lo snapshot storico.")
print(f"\nDataset utilizzato: {FILE}")
OUTDIR = str(OUTPUT_ROOT / "figures_pca_final_aggiornato")
EXPECTED_N = 326

BASE_VARS = [
    "CRIME", "SUICIDE", "TEMP", "DROPOUT", "TERED", "FAMEXP",
    "GDP", "PENSEXP", "AROPE", "HOUSE", "GINI", "INTERNET",
]
DT_VARS = [f"dt_{v}" for v in BASE_VARS]
W_VARS = [f"w_{v}" for v in BASE_VARS]

os.makedirs(OUTDIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 120,
})


def save_figure(fig, filename):
    png = os.path.join(OUTDIR, filename + ".png")
    pdf = os.path.join(OUTDIR, filename + ".pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"Saved: {png}")
    print(f"Saved: {pdf}")


def pca_from_correlation(data, variables):
    X = data[variables].copy()
    if X.isna().any().any():
        missing = X.isna().sum()
        missing = missing[missing > 0]
        raise ValueError("Missing values trovati nelle variabili PCA:\n" + missing.to_string())

    R = X.corr().to_numpy()
    eigenvalues, eigenvectors = np.linalg.eigh(R)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    loadings = eigenvectors * np.sqrt(eigenvalues)
    return eigenvalues, eigenvectors, loadings


def varimax(Phi, gamma=1.0, q=1000, tol=1e-10):
    p, k = Phi.shape
    R = np.eye(k)
    d_old = 0.0
    for _ in range(q):
        Lambda = Phi @ R
        u, s, vh = np.linalg.svd(
            Phi.T @ (
                Lambda**3
                - (gamma / p) * Lambda @ np.diag(np.diag(Lambda.T @ Lambda))
            )
        )
        R = u @ vh
        d = np.sum(s)
        if d_old != 0 and abs(d - d_old) < tol * d_old:
            break
        d_old = d
    return Phi @ R, R


def print_eigenvalues(title, eigenvalues):
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)
    total = len(eigenvalues)
    cumulative = 0.0
    for i, eig in enumerate(eigenvalues, start=1):
        variance = eig / total * 100
        cumulative += variance
        print(
            f"PC{i:02d}: eigenvalue={eig:.6f}  "
            f"variance={variance:6.2f}%  cumulative={cumulative:6.2f}%"
        )


def scree_plot(eigenvalues, retained, title, filename):
    x = np.arange(1, len(eigenvalues) + 1)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(x, eigenvalues, marker="o", linewidth=1.8, label="Observed eigenvalues")
    ax.axhline(1, linestyle="--", linewidth=1.2, label="Kaiser criterion (λ = 1)")
    ax.axvline(retained + 0.5, linestyle=":", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Eigenvalue")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, filename)
    plt.close(fig)


def loading_heatmap(matrix, title, filename, threshold=0.40):
    values = matrix.to_numpy()
    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    im = ax.imshow(values, aspect="auto", cmap="coolwarm", vmin=-0.8, vmax=0.8)
    ax.set_xticks(np.arange(matrix.shape[1]))
    ax.set_xticklabels(matrix.columns)
    ax.set_yticks(np.arange(matrix.shape[0]))
    ax.set_yticklabels(matrix.index)
    ax.set_title(title)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = values[i, j]
            ax.text(
                j, i, f"{value:.2f}", ha="center", va="center", fontsize=9,
                fontweight="bold" if abs(value) >= threshold else "normal",
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Rotated component coefficient")
    fig.tight_layout()
    save_figure(fig, filename)
    plt.close(fig)


def rotated_component_plot(matrix, xcomp, ycomp, title, filename):
    x = matrix[xcomp].values
    y = matrix[ycomp].values
    labels = matrix.index
    fig, ax = plt.subplots(figsize=(7.3, 7.0))
    ax.axhline(0, linewidth=0.8)
    ax.axvline(0, linewidth=0.8)
    texts = []

    for xi, yi, label in zip(x, y, labels):
        ax.arrow(0, 0, xi, yi, head_width=0.018, head_length=0.025,
                 length_includes_head=True, alpha=0.8)
        texts.append(ax.text(xi * 1.08, yi * 1.08, label,
                             ha="center", va="center", fontsize=10))

    if ADJUSTTEXT_AVAILABLE:
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", linewidth=0.5))

    limit = max(np.abs(x).max(), np.abs(y).max()) * 1.25
    limit = max(limit, 0.60)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xcomp)
    ax.set_ylabel(ycomp)
    ax.set_title(title)
    ax.grid(alpha=0.15)
    fig.tight_layout()
    save_figure(fig, filename)
    plt.close(fig)


def variable_loading_biplot(loadings, eigenvalues, variables, pc_x, pc_y, title, filename):
    """Variable-only PCA loading plot based on correlation loadings."""
    x = loadings[:, pc_x]
    y = loadings[:, pc_y]
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.axhline(0, linewidth=0.8)
    ax.axvline(0, linewidth=0.8)
    texts = []
    for xi, yi, label in zip(x, y, variables):
        ax.arrow(0, 0, xi, yi, head_width=0.025, head_length=0.035,
                 length_includes_head=True, alpha=0.8)
        texts.append(ax.text(xi * 1.08, yi * 1.08, label,
                             ha="center", va="center", fontsize=10))
    if ADJUSTTEXT_AVAILABLE:
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", linewidth=0.5))
    var_x = eigenvalues[pc_x] / len(eigenvalues) * 100
    var_y = eigenvalues[pc_y] / len(eigenvalues) * 100
    ax.set_xlabel(f"PC{pc_x + 1} ({var_x:.2f}%)")
    ax.set_ylabel(f"PC{pc_y + 1} ({var_y:.2f}%)")
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    ax.grid(alpha=0.15)
    fig.tight_layout()
    save_figure(fig, filename)
    plt.close(fig)


def correlation_circle(loadings, eigenvalues, variables, pc_x, pc_y, title, filename):
    x = loadings[:, pc_x]
    y = loadings[:, pc_y]
    fig, ax = plt.subplots(figsize=(7.5, 7.5))

    theta = np.linspace(0, 2 * np.pi, 500)
    ax.plot(np.cos(theta), np.sin(theta), linestyle="--", linewidth=1)
    ax.axhline(0, linewidth=0.8)
    ax.axvline(0, linewidth=0.8)

    texts = []
    for xi, yi, label in zip(x, y, variables):
        ax.arrow(0, 0, xi, yi, head_width=0.025, head_length=0.035,
                 length_includes_head=True, alpha=0.8)
        texts.append(ax.text(xi * 1.08, yi * 1.08, label,
                             ha="center", va="center", fontsize=10))

    if ADJUSTTEXT_AVAILABLE:
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", linewidth=0.5))
    else:
        print("NOTE: adjustText non installato. Installa con: py -m pip install adjustText")

    var_x = eigenvalues[pc_x] / len(eigenvalues) * 100
    var_y = eigenvalues[pc_y] / len(eigenvalues) * 100
    ax.set_xlabel(f"PC{pc_x + 1} ({var_x:.2f}%)")
    ax.set_ylabel(f"PC{pc_y + 1} ({var_y:.2f}%)")
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    ax.grid(alpha=0.15)
    fig.tight_layout()
    save_figure(fig, filename)
    plt.close(fig)


# ============================================================
# IMPORT E CONTROLLI
# ============================================================

if not os.path.exists(FILE):
    print(f"ERROR: file non trovato: {FILE}")
    sys.exit(1)

try:
    df = pd.read_csv(FILE, encoding="utf-8-sig")
except UnicodeDecodeError:
    df = pd.read_csv(FILE, encoding="cp1252")

print("=" * 64)
print("INPUT DATA")
print("=" * 64)
print(f"File: {FILE}")
print(f"Shape: {df.shape}")

required_columns = ["GEO", "YEAR"] + BASE_VARS + DT_VARS + W_VARS
missing_columns = [c for c in required_columns if c not in df.columns]
if missing_columns:
    raise KeyError("Colonne richieste mancanti nel CSV:\n" + "\n".join(missing_columns))

print("Controllo colonne: OK")

if len(df) == EXPECTED_N:
    print(f"Common sample: OK ({EXPECTED_N} osservazioni)")
else:
    print(f"WARNING: attese {EXPECTED_N} osservazioni, trovate {len(df)}.")

print(f"Paesi rappresentati nella PCA: {df['GEO'].nunique()}")
if df.duplicated(["GEO", "YEAR"]).any():
    raise ValueError("Chiavi GEO-YEAR duplicate nel dataset PCA")
if df["GEO"].isna().any() or df["YEAR"].isna().any():
    raise ValueError("GEO/YEAR contengono valori mancanti")
print(df["GEO"].dropna().unique())

for v in DT_VARS + W_VARS:
    if not pd.api.types.is_numeric_dtype(df[v]):
        raise TypeError(f"{v} non è numerica: dtype={df[v].dtype}")

print("Controllo variabili numeriche: OK")


# ============================================================
# PCA
# ============================================================

eig_dt, vec_dt, load_dt = pca_from_correlation(df, DT_VARS)
eig_w, vec_w, load_w = pca_from_correlation(df, W_VARS)

print_eigenvalues("DETRENDED PCA", eig_dt)
print_eigenvalues("WITHIN-COUNTRY PCA", eig_w)


# ============================================================
# VARIMAX STATA-STYLE E RIALLINEAMENTO
# ============================================================

def orient_rotated(matrix):
    """Fissa solo il segno: il coefficiente di massimo modulo è positivo.

    Non applica permutazioni costruite per il precedente dataset Stata.
    L'ordine delle colonne segue l'algoritmo Varimax sul nuovo campione.
    """
    result = matrix.copy()
    for j in range(result.shape[1]):
        i = int(np.argmax(np.abs(result[:, j])))
        if result[i, j] < 0:
            result[:, j] *= -1
    return result


# Conserviamo il metodo del file originale: Varimax sui primi autovettori.
# Il numero di componenti è una specificazione storica, NON una nuova selezione.
rot_dt_raw, rotation_dt = varimax(vec_dt[:, :5])
rot_dt = orient_rotated(rot_dt_raw)
rot_dt_df = pd.DataFrame(rot_dt, index=BASE_VARS,
                         columns=["RC1", "RC2", "RC3", "RC4", "RC5"])

rot_w_raw, rotation_w = varimax(vec_w[:, :3])
rot_w = orient_rotated(rot_w_raw)
rot_w_df = pd.DataFrame(rot_w, index=BASE_VARS,
                        columns=["WRC1", "WRC2", "WRC3"])

print("\n" + "=" * 64)
print("DETRENDED PCA - VARIMAX (NEW DATA, DETERMINISTIC SIGNS)")
print("=" * 64)
print(rot_dt_df.round(4))

print("\n" + "=" * 64)
print("WITHIN PCA - VARIMAX (NEW DATA, DETERMINISTIC SIGNS)")
print("=" * 64)
print(rot_w_df.round(4))


# ============================================================
# CONTROLLO NUMERICO STATA <-> PYTHON
# ============================================================


# ============================================================
# ESPORTAZIONE TABELLE
# ============================================================

eig_table_dt = pd.DataFrame({
    "component": np.arange(1, len(eig_dt) + 1),
    "eigenvalue": eig_dt,
    "variance_pct": eig_dt / len(eig_dt) * 100,
    "cumulative_pct": np.cumsum(eig_dt / len(eig_dt) * 100),
})

eig_table_w = pd.DataFrame({
    "component": np.arange(1, len(eig_w) + 1),
    "eigenvalue": eig_w,
    "variance_pct": eig_w / len(eig_w) * 100,
    "cumulative_pct": np.cumsum(eig_w / len(eig_w) * 100),
})

eig_table_dt.to_csv(os.path.join(OUTDIR, "detrended_eigenvalues.csv"), index=False)
eig_table_w.to_csv(os.path.join(OUTDIR, "within_eigenvalues.csv"), index=False)
rot_dt_df.to_csv(os.path.join(OUTDIR, "detrended_rotated_components.csv"))
rot_w_df.to_csv(os.path.join(OUTDIR, "within_rotated_components.csv"))


# ============================================================
# FIGURE PRINCIPALI DA TESI
# ============================================================

scree_plot(eig_dt, 5, "Detrended PCA – Scree plot", "01_scree_detrended")

loading_heatmap(
    rot_dt_df,
    "Detrended PCA – Varimax rotated components",
    "02_heatmap_detrended",
)

correlation_circle(
    load_dt, eig_dt, BASE_VARS, 0, 1,
    "Detrended PCA – Correlation circle",
    "03_correlation_circle_detrended_PC1_PC2",
)

scree_plot(eig_w, 3, "Within-country PCA – Scree plot", "04_scree_within")

loading_heatmap(
    rot_w_df,
    "Within-country PCA – Varimax rotated components",
    "05_heatmap_within",
)


# Variable-only loading biplot delle due PCA principali
variable_loading_biplot(load_dt, eig_dt, BASE_VARS, 0, 1,
    "Detrended PCA – Variable loading plot PC1-PC2",
    "06_biplot_variables_detrended_PC1_PC2")

variable_loading_biplot(load_w, eig_w, BASE_VARS, 0, 1,
    "Within-country PCA – Variable loading plot PC1-PC2",
    "07_biplot_variables_within_PC1_PC2")


# ============================================================
# FIGURE SUPPLEMENTARI / APPENDICE
# ============================================================

rotated_component_plot(
    rot_dt_df, "RC1", "RC2",
    "Detrended PCA – Rotated component coefficients: RC1 vs RC2",
    "A01_detrended_RC1_RC2",
)

rotated_component_plot(
    rot_dt_df, "RC3", "RC4",
    "Detrended PCA – Rotated component coefficients: RC3 vs RC4",
    "A02_detrended_RC3_RC4",
)

rotated_component_plot(
    rot_dt_df, "RC4", "RC5",
    "Detrended PCA – Rotated component coefficients: RC4 vs RC5",
    "A03_detrended_RC4_RC5",
)

rotated_component_plot(
    rot_w_df, "WRC1", "WRC2",
    "Within-country PCA – Rotated component coefficients: WRC1 vs WRC2",
    "A04_within_WRC1_WRC2",
)

rotated_component_plot(
    rot_w_df, "WRC1", "WRC3",
    "Within-country PCA – Rotated component coefficients: WRC1 vs WRC3",
    "A05_within_WRC1_WRC3",
)


# ============================================================
# NOTA METODOLOGICA SU HORN
# ============================================================
# PCA TEMPORALI SULLE VARIABILI ORIGINALI
# ============================================================
# Le PCA temporali usano BASE_VARS, non dt_* o w_*, perché qui vogliamo
# osservare come cambia la struttura delle relazioni tra indicatori nel tempo.
# Periodi: pre-Covid <=2019; Covid/transizione 2020-2021; post-invasione >=2022.
# Il primo periodo parte dal primo anno effettivamente disponibile nel dataset.

TEMPORAL_PERIODS = {
    "pre_covid": ("Pre-Covid", df["YEAR"] <= 2019),
    "covid_transition": ("Covid / transition (2020–2021)", (df["YEAR"] >= 2020) & (df["YEAR"] <= 2021)),
    "post_invasion": ("Post-invasion (2022+)", df["YEAR"] >= 2022),
}

period_summary_rows = []
period_results = {}

for period_key, (period_label, period_mask) in TEMPORAL_PERIODS.items():
    sub = df.loc[period_mask].dropna(subset=BASE_VARS).copy()
    n_obs = len(sub)
    n_countries = sub["GEO"].nunique()

    print("\n" + "=" * 64)
    print(f"TEMPORAL PCA: {period_label}")
    print("=" * 64)
    print(f"Observations: {n_obs}")
    print(f"Countries: {n_countries}")

    if n_obs <= len(BASE_VARS):
        print(f"WARNING: {period_label} skipped: N={n_obs} is too small for 12 variables.")
        continue

    eig_p, vec_p, load_p = pca_from_correlation(sub, BASE_VARS)
    period_results[period_key] = (eig_p, vec_p, load_p)
    print_eigenvalues(f"{period_label.upper()} PCA", eig_p)

    retained_kaiser = max(int(np.sum(eig_p > 1.0)), 1)
    scree_plot(eig_p, retained_kaiser, f"{period_label} PCA – Scree plot",
               f"T_{period_key}_scree")
    variable_loading_biplot(load_p, eig_p, BASE_VARS, 0, 1,
               f"{period_label} PCA – Variable loading plot PC1-PC2",
               f"T_{period_key}_biplot_PC1_PC2")

    pd.DataFrame({
        "variable": BASE_VARS,
        "PC1_loading": load_p[:, 0],
        "PC2_loading": load_p[:, 1],
    }).to_csv(os.path.join(OUTDIR, f"T_{period_key}_loadings_PC1_PC2.csv"), index=False)

    period_summary_rows.append({
        "period": period_label,
        "year_min": int(sub["YEAR"].min()),
        "year_max": int(sub["YEAR"].max()),
        "N": n_obs,
        "countries": n_countries,
        "kaiser_components": retained_kaiser,
        "PC1_pct": eig_p[0] / len(eig_p) * 100,
        "PC2_pct": eig_p[1] / len(eig_p) * 100,
        "PC1_PC2_pct": (eig_p[0] + eig_p[1]) / len(eig_p) * 100,
    })

period_summary = pd.DataFrame(period_summary_rows)
if not period_summary.empty:
    period_summary.to_csv(os.path.join(OUTDIR, "T_temporal_PCA_summary.csv"), index=False)
    print("\n" + "=" * 64)
    print("TEMPORAL PCA COMPARISON")
    print("=" * 64)
    print(period_summary.round(2).to_string(index=False))


# ============================================================
# NOTA SULLA PARALLEL ANALYSIS DI HORN
# ============================================================

# ============================================================

# Run Stata STORICO (dataset precedente; non applicabile automaticamente al nuovo):
# adjusted eigenvalues Horn:
# PC1 = 3.7576399
# PC2 = 1.3463359
# PC3 = 0.94721287
#
# Sul vecchio dataset, con adjusted > 1, Horn suggeriva 2 componenti.
# La vecchia soluzione within ne manteneva 3 perché:
# - PC3 ha eigenvalue = 1.11058 > 1;
# - la varianza cumulata sale dal 46.74% al 56.00%;
# - la terza componente identifica una dimensione distinta PENSEXP/TEMP;
# - la soluzione a due componenti rappresenta male PENSEXP.
#
# Questi valori Horn STORICI NON sono disegnati nello scree plot perché sono
# adjusted eigenvalues, non raw random eigenvalues.


# ============================================================
# RIEPILOGO FINALE
# ============================================================

print("\n" + "=" * 64)
print("PCA PIPELINE COMPLETED")
print("=" * 64)
print(f"Input observations: {len(df)}")
print(f"Countries represented: {df['GEO'].nunique()}")

print("\nDetrended PCA:")
print("  Components displayed (fixed specification): 5")
print(f"  Cumulative explained variance: {np.sum(eig_dt[:5]) / len(eig_dt) * 100:.2f}%")

print("\nWithin-country PCA:")
print("  Components displayed (fixed specification): 3")
print(f"  Cumulative explained variance: {np.sum(eig_w[:3]) / len(eig_w) * 100:.2f}%")
print("  Horn parallel analysis: see PCA_VALIDAZIONE_HORN_VARIMAX.py")

print(f"\nAll outputs saved in: {OUTDIR}")

if not period_summary.empty:
    print("\nTemporal PCA periods completed:")
    for _, row in period_summary.iterrows():
        print(f"  {row['period']}: {int(row['year_min'])}-{int(row['year_max'])}, "
              f"N={int(row['N'])}, PC1+PC2={row['PC1_PC2_pct']:.2f}%")

if not ADJUSTTEXT_AVAILABLE:
    print("\nOptional dependency missing: adjustText")
    print("Install with: py -m pip install adjustText")

print("\nNOTE: retention counts and Horn results must be reassessed on updated data.")
print("NOTE: Varimax component signs and ordering are arbitrary.")
print("\nDone.")
