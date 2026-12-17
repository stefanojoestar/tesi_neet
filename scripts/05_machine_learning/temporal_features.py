"""Fold-specific retrospective preprocessing; no post-cutoff observations used in fitting."""
from pathlib import Path
import pandas as pd
import numpy as np
PANEL = pd.read_excel(Path(__file__).resolve().parents[2] / 'data' / 'Master_Panel_TEST_VALIDATO.xlsx', sheet_name='Panel')
PILLARS = [(['UNEMP','INAC','OVQ'],2), (['DROPOUT','TERED'],2), (['AROPE','HOUSE','GINI','GDP'],3), (['FAMEXP','INTERNET'],2)]
PROTECTIVE = {'TERED','GDP','FAMEXP','INTERNET'}

def transform_fold(train, test):
    cutoff = int(train.YEAR.max())
    end = max(cutoff, int(test.YEAR.max())) if len(test) else cutoff
    panel = PANEL.loc[PANEL.YEAR.between(2007,end)].copy().sort_values(['GEO','YEAR'])
    fit = panel.YEAR <= cutoff
    overlap = panel.loc[fit & panel.YEAR.between(2015,2020)].dropna(subset=['AROPE_OLD','AROPE_NEW'])
    delta = (overlap.AROPE_NEW-overlap.AROPE_OLD).groupby(overlap.GEO).mean()
    panel['AROPE'] = panel.AROPE_NEW.fillna(panel.AROPE_OLD + panel.GEO.map(delta))
    scores=[]
    for cols, minimum in PILLARS:
        x=panel[cols]; mu=x.loc[fit].mean(); sd=x.loc[fit].std(ddof=1).replace(0,np.nan)
        z=(x-mu)/sd
        for c in set(cols)&PROTECTIVE: z[c]=-z[c]
        scores.append(z.mean(axis=1).where(z.notna().sum(axis=1)>=minimum))
    panel['EIRI_Z']=pd.concat(scores,axis=1).mean(axis=1,skipna=False)
    panel['EIRI_LAG1']=panel.groupby('GEO').EIRI_Z.shift().where(panel.groupby('GEO').YEAR.diff().eq(1))
    panel['EIRI_CHANGE_1Y']=panel.EIRI_Z-panel.EIRI_LAG1
    lookup=panel.set_index(['GEO','YEAR'])
    def apply(frame):
        out=frame.copy(); keys=pd.MultiIndex.from_frame(out[['GEO','YEAR']]);
        for c in ['AROPE','EIRI_Z','EIRI_LAG1','EIRI_CHANGE_1Y']:
            out[c]=lookup[c].reindex(keys).to_numpy()
        return out
    return apply(train),apply(test)
