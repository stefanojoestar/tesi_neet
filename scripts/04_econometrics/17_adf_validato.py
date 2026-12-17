from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

VARIABLES = ['NEETRATE','CRIME','SUICIDE','TEMP','DROPOUT','TERED','FAMEXP','GDP','PENSEXP','AROPE','HOUSE','GINI','INTERNET']

def test(x):
    r = dict(N=len(x), ADF=np.nan, p=np.nan, lag=np.nan, nobs=np.nan, reject=None, status='insufficient observations')
    if len(x)<8: return r
    if np.ptp(x)==0:
        r['status']='constant series'; return r
    try:
        a=adfuller(x, regression='c', autolag='AIC')
        r.update(ADF=a[0],p=a[1],lag=a[2],nobs=a[3],reject=bool(a[1]<.05),status='ok',critical_5pct=a[4]['5%'])
    except (ValueError, np.linalg.LinAlgError) as e: r['status']=str(e)
    return r

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('master',type=Path); parser.add_argument('--output',type=Path,default=Path('adf_validato')); args=parser.parse_args()
    d=pd.read_excel(args.master,sheet_name='Panel'); assert not d.duplicated(['GEO','YEAR']).any(), 'Duplicate country-year'
    rows=[]
    for v in VARIABLES:
        for country,g in d.groupby('GEO'):
            s=pd.to_numeric(g.set_index('YEAR')[v],errors='coerce').replace([np.inf,-np.inf],np.nan).dropna().sort_index()
            blocks=[b for _,b in s.groupby(np.cumsum(np.r_[True,np.diff(s.index)!=1]))] if len(s) else []
            b=max(blocks,key=lambda b:(len(b),b.index[-1])) if blocks else s
            for spec,x in [('level',b.to_numpy()),('diff1',np.diff(b.to_numpy()))]:
                rows.append(dict(variable=v,GEO=country,spec=spec,start=b.index[0]+(spec=='diff1') if len(b) else None,end=b.index[-1] if len(b) else None,N_available=len(s),**test(x)))
    a=pd.DataFrame(rows); args.output.mkdir(parents=True,exist_ok=True)
    a.to_csv(args.output/'adf_all_country_variable.csv',index=False)
    n=a[a.variable=='NEETRATE']; n.to_csv(args.output/'adf_neet_country.csv',index=False)
    summary=[]
    for v in VARIABLES:
        row={'variable':v}
        for spec in ['level','diff1']:
            z=a[(a.variable==v)&(a.spec==spec)&(a.status=='ok')]; k=int(z.reject.sum()); row.update({spec+'_tested':len(z),spec+'_rejected':k,spec+'_pct':100*k/len(z) if len(z) else np.nan})
        summary.append(row)
    summary=pd.DataFrame(summary); summary.to_csv(args.output/'adf_summary.csv',index=False); print(summary.to_string(index=False)); print(n.pivot(index='GEO',columns='spec',values=['N','ADF','p']).round(4).to_string())
if __name__=='__main__': main()
