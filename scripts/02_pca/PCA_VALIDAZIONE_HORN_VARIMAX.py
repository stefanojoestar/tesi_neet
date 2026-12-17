"""Validazione PCA: parallel analysis di Horn e soluzioni Varimax alternative.

Input: PCA_FINAL_Python.csv generato dal Master Panel validato.
Dipendenze: pip install numpy pandas matplotlib

La parallel analysis usa 2.000 permutazioni indipendenti per colonna
(seme 2026). Non preserva la dipendenza temporale del panel.
La rotazione usa Varimax ortogonale con normalizzazione di Kaiser;
i coefficienti ruotati sono correlation loadings, non i coefficienti
normalizzati degli autovettori riportati da alcune procedure Stata.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INPUT = ROOT.parents[1] / 'outputs' / 'pca' / 'pca_dataset_rigenerato' / 'PCA_FINAL_Python.csv'
OUT = ROOT.parents[1] / 'outputs' / 'pca' / 'validazione_pca_horn_varimax'
VARIABLES = ['CRIME','SUICIDE','TEMP','DROPOUT','TERED','FAMEXP',
             'GDP','PENSEXP','AROPE','HOUSE','GINI','INTERNET']
N_PERMUTATIONS = 2000
SEED = 2026


def pca(X):
    R = np.corrcoef(X, rowvar=False)
    eig, vec = np.linalg.eigh(R)
    order = np.argsort(eig)[::-1]
    return eig[order], vec[:, order]


def varimax(loadings, kaiser=True, max_iter=1000, tol=1e-10):
    p, k = loadings.shape
    norms = np.sqrt((loadings**2).sum(axis=1)) if kaiser else np.ones(p)
    if np.any(norms < 1e-12):
        raise ValueError('Normalizzazione Kaiser non definita per una variabile.')
    phi = loadings / norms[:, None]
    rotation = np.eye(k)
    previous = 0.0
    for _ in range(max_iter):
        lam = phi @ rotation
        u, singular, vt = np.linalg.svd(
            phi.T @ (lam**3 - (lam @ np.diag(np.sum(lam**2, axis=0))) / p)
        )
        rotation = u @ vt
        objective = singular.sum()
        if previous and abs(objective - previous) < tol * max(previous, 1):
            break
        previous = objective
    result = loadings @ rotation
    # Segno deterministico: coefficiente massimo in valore assoluto positivo.
    for j in range(k):
        if result[np.argmax(np.abs(result[:, j])), j] < 0:
            result[:, j] *= -1
    return result


def horn(X, observed, seed):
    rng = np.random.default_rng(seed)
    n, p = X.shape
    random_eigenvalues = np.empty((N_PERMUTATIONS, p))
    for i in range(N_PERMUTATIONS):
        permuted = np.column_stack([X[rng.permutation(n), j] for j in range(p)])
        random_eigenvalues[i] = pca(permuted)[0]
    mean = random_eigenvalues.mean(axis=0)
    q95 = np.quantile(random_eigenvalues, .95, axis=0)
    result = pd.DataFrame({
        'component': np.arange(1, p+1), 'observed_eigenvalue': observed,
        'random_mean': mean, 'random_q95': q95,
        'kaiser_keep': observed > 1,
        'horn_mean_keep': observed > mean,
        'horn_q95_keep': observed > q95,
    })
    return result


def run(label, prefix, alternatives, seed):
    cols = [prefix + v for v in VARIABLES]
    X = df[cols].apply(pd.to_numeric, errors='raise').to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError(f'Valori non finiti nelle variabili {prefix}')
    sd = X.std(axis=0, ddof=1)
    if np.any(sd == 0):
        raise ValueError(f'Variabili costanti in {label}')
    X = (X - X.mean(axis=0)) / sd
    eig, vec = pca(X)
    comparison = horn(X, eig, seed)
    comparison.to_csv(OUT / f'{label}_horn.csv', index=False)
    print(f'\n{label.upper()} — Horn, {N_PERMUTATIONS} permutazioni')
    print(comparison.round(5).to_string(index=False))
    print('Componenti Kaiser:', int(comparison.kaiser_keep.sum()))
    print('Componenti Horn (media):', int(comparison.horn_mean_keep.sum()))
    print('Componenti Horn (95%):', int(comparison.horn_q95_keep.sum()))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    positions = comparison.component.to_numpy()
    ax.plot(positions, eig, 'o-', label='Autovalori osservati')
    ax.plot(positions, comparison.random_mean, 's--', label='Horn: media simulata')
    ax.plot(positions, comparison.random_q95, '^--', label='Horn: 95° percentile')
    ax.axhline(1, color='gray', linestyle=':', label='Kaiser (λ=1)')
    ax.set(xticks=positions, xlabel='Componente', ylabel='Autovalore',
           title=f'{label} — Parallel analysis di Horn')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / f'{label}_horn.png', dpi=220)
    plt.close(fig)

    for k in alternatives:
        loadings = vec[:, :k] * np.sqrt(eig[:k])
        rotated = varimax(loadings, kaiser=True)
        columns = [f'RC{j}' for j in range(1, k+1)]
        matrix = pd.DataFrame(rotated, index=VARIABLES, columns=columns)
        matrix.to_csv(OUT / f'{label}_varimax_{k}_componenti.csv', index_label='variable')
        print(f'\n{label}: soluzione Varimax a {k} componenti (correlation loadings)')
        print(matrix.round(3).to_string())
        fig, ax = plt.subplots(figsize=(max(7, 1.35*k+3), 7))
        im = ax.imshow(matrix.to_numpy(), cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
        ax.set_xticks(np.arange(k), labels=columns)
        ax.set_yticks(np.arange(len(VARIABLES)), labels=VARIABLES)
        ax.set_title(f'{label}: Varimax, {k} componenti')
        for i in range(len(VARIABLES)):
            for j in range(k):
                ax.text(j, i, f'{rotated[i,j]:.2f}', ha='center', va='center', fontsize=9)
        fig.colorbar(im, ax=ax, label='Correlation loading')
        fig.tight_layout()
        fig.savefig(OUT / f'{label}_varimax_{k}_componenti.png', dpi=220)
        plt.close(fig)


if __name__ == '__main__':
    if not INPUT.exists():
        raise FileNotFoundError(f'File mancante: {INPUT}')
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        df = pd.read_csv(INPUT, encoding='utf-8-sig')
    except UnicodeDecodeError:
        df = pd.read_csv(INPUT, encoding='cp1252')
    required = ['GEO', 'YEAR'] + [p+v for p in ('dt_', 'w_') for v in VARIABLES]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'Colonne mancanti: {missing}')
    if df.duplicated(['GEO','YEAR']).any():
        raise ValueError('Chiavi GEO/YEAR duplicate')
    print(f'Dataset: {INPUT.name}; N={len(df)}; paesi={df.GEO.nunique()}')
    run('detrended', 'dt_', [3, 4, 5], SEED)
    run('within', 'w_', [2, 3, 4], SEED+1)
    print(f'\nOutput salvati in: {OUT}')
    print('NOTA: Horn permutazionale non conserva la struttura longitudinale del panel.')
