
"""Rigenera il dataset PCA dal Master Panel validato.

Ricostruzione dei passaggi documentati in PCA_COMMON_SAMPLE.log:
complete case su 12 indicatori, residualizzazione per anno sul campione comune,
centratura entro paese e PCA su matrice di correlazione (5 detrended, 4 within intermedi; soluzione principale within a 3 nel modulo successivo).

Output in cartella pca_dataset_rigenerato; non sovrascrive gli originali.
Dipendenze: pip install pandas numpy openpyxl
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUT = ROOT.parents[1] / 'data' / 'Master_Panel_TEST_VALIDATO.xlsx'
OUT = ROOT.parents[1] / 'outputs' / 'pca' / 'pca_dataset_rigenerato'
VARS = ['CRIME','SUICIDE','TEMP','DROPOUT','TERED','FAMEXP',
        'GDP','PENSEXP','AROPE','HOUSE','GINI','INTERNET']


def pca_scores(data, cols, k):
    z = (data[cols] - data[cols].mean()) / data[cols].std(ddof=1)
    corr = z.corr().to_numpy()
    eigenvalues, vectors = np.linalg.eigh(corr)
    ix = np.argsort(eigenvalues)[::-1]
    eigenvalues, vectors = eigenvalues[ix], vectors[:, ix]
    # Orientamento deterministico (il segno è arbitrario)
    for j in range(vectors.shape[1]):
        if vectors[np.argmax(np.abs(vectors[:, j])), j] < 0:
            vectors[:, j] *= -1
    scores = z.to_numpy() @ vectors[:, :k]
    return scores, eigenvalues, vectors, z


def varimax(loadings, iterations=1000, tol=1e-10):
    """Varimax ortogonale Kaiser, con normalizzazione per riga (stile Stata)."""
    p, k = loadings.shape
    norms = np.sqrt((loadings**2).sum(axis=1))
    normalized = loadings / norms[:, None]
    rot = np.eye(k)
    prev = 0.
    for _ in range(iterations):
        L = normalized @ rot
        u, s, vh = np.linalg.svd(normalized.T @ (L**3 - (L @ np.diag((L**2).sum(axis=0))) / p))
        rot = u @ vh
        if prev and (s.sum() - prev) < tol * prev:
            break
        prev = s.sum()
    return rot


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f'Manca il Master Panel: {INPUT}')
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_excel(INPUT, sheet_name='Panel')
    missing = [c for c in ['GEO','YEAR'] + VARS if c not in df.columns]
    if missing:
        raise ValueError(f'Colonne mancanti: {missing}')
    if df.duplicated(['GEO','YEAR']).any():
        raise ValueError('Chiavi GEO/YEAR duplicate')
    df['YEAR'] = pd.to_numeric(df['YEAR'], errors='raise').astype(int)
    for col in VARS:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['GEO1'] = pd.Categorical(df['GEO'], categories=sorted(df['GEO'].unique())).codes + 1
    df['pca_miss'] = df[VARS].isna().sum(axis=1).astype('int16')
    df['pca_sample'] = (df['pca_miss'] == 0).astype('int8')
    df['n_pca'] = df.groupby('GEO')['pca_sample'].transform('sum').astype('int16')
    mask = df['pca_sample'].eq(1)
    sample = df.loc[mask].copy()
    if len(sample) <= len(VARS):
        raise ValueError('Campione completo insufficiente')
    # regress v i.YEAR if pca_sample -> residuo v - media dell'anno nel campione
    for v in VARS:
        df[f'dt_{v}'] = np.nan
        df.loc[mask, f'dt_{v}'] = (sample[v] - sample.groupby('YEAR')[v].transform('mean')).to_numpy()
        df[f'mean_{v}'] = np.nan
        df[f'w_{v}'] = np.nan
        means = sample.groupby('GEO')[v].transform('mean')
        df.loc[mask, f'mean_{v}'] = means.to_numpy()
        df.loc[mask, f'w_{v}'] = (sample[v] - means).to_numpy()

    results = []
    for prefix, count, scoreprefix, rotatedprefix in [('dt_',5,'PC','RC'), ('w_',4,'PC','RC')]:
        cols = [prefix + v for v in VARS]
        scores, eig, vec, z = pca_scores(df.loc[mask], cols, count)
        loading = vec[:, :count] * np.sqrt(eig[:count])
        rotation = varimax(loading)
        # Stata PCA rotation applies to normalized eigenvectors/scores; scaling
        # rotated scores to unit-variance-factor conventions can differ.
        rotated_scores = scores @ rotation
        suffix = 'dt' if prefix == 'dt_' else 'w'
        for j in range(count):
            df[f'PC{j+1}_{suffix}'] = np.nan
            df.loc[mask, f'PC{j+1}_{suffix}'] = scores[:, j]
            df[f'RC{j+1}_{suffix}'] = np.nan
            df.loc[mask, f'RC{j+1}_{suffix}'] = rotated_scores[:, j]
        results.append(pd.DataFrame({'analisi': suffix, 'componente': np.arange(1,len(eig)+1),
                                     'autovalore':eig, 'varianza_pct':eig/len(VARS)*100}))
    # Alias per i nomi di score presenti nel DTA precedente.
    for j in range(1,6):
        df[f'DRC{j}'] = df[f'RC{j}_dt']
    for j in range(1,4):
        df[f'WRC{j}'] = df[f'RC{j}_w']

    dta = OUT / 'Master_Panel_PCA_FINAL.dta'
    xlsx = OUT / 'Master_Panel_PCA_FINAL.xlsx'
    csv = OUT / 'PCA_FINAL_Python.csv'
    # Stata non accetta colonne object non stringa; normalizzazione prudente
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype('string').fillna('')
    df.to_stata(dta, write_index=False, version=118)
    df.to_excel(xlsx, index=False)
    df.loc[mask, ['GEO','YEAR'] + VARS + ['dt_'+v for v in VARS] + ['w_'+v for v in VARS]].to_csv(csv, index=False)
    pd.concat(results).to_csv(OUT / 'autovalori_pca.csv', index=False)
    print(f'Input: {INPUT.name}')
    print(f'Panel: N={len(df)}, paesi={df.GEO.nunique()}')
    print(f'Common sample: N={mask.sum()}, paesi={sample.GEO.nunique()}, anni={sample.YEAR.min()}-{sample.YEAR.max()}')
    print(f'Creati: {dta}, {xlsx}, {csv}')
    print('NOTA: gli score Varimax vanno verificati rispetto a Stata; autovalori e trasformazioni sono replicabili.')

if __name__ == '__main__':
    main()
