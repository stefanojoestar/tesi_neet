"""Audit frozen forecasts; fetch external 2024 observations separately."""
from pathlib import Path
import pandas as pd
import requests
import json
from datetime import datetime, timezone
root=Path(__file__).resolve().parents[2]
src=root/'outputs/scott/forecast2030'
out=root/'outputs/scott/reviewer_forecast'; out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(src/'12_multihorizon_predictions.csv'); d=d[d.model.eq('Persistence')].copy(); d['error']=d.predicted-d.observed
for label,frame in [('all',d),('italy',d[d.GEO.eq('Italy')])]:
    frame.groupby('horizon').error.agg(N='count',ME='mean',median='median').to_csv(out/f'bias_{label}.csv')
if __name__=='__main__':
    url='https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/edat_lfse_20'
    params=dict(lang='en',freq='A',age='Y15-29',sex='T',unit='PC',training='NO_FE_NO_NFE',wstatus='NEMP',time='2024')
    r=requests.get(url,params=params,timeout=120); r.raise_for_status(); j=r.json()
    assert all(j['size'][i]==1 for i,k in enumerate(j['id']) if k!='geo')
    (out/'eurostat_2024.json').write_text(r.text,encoding='utf-8')
    (out/'provenance.json').write_text(json.dumps(dict(url=r.url,retrieved_utc=datetime.now(timezone.utc).isoformat()),indent=2))
    geo=j['dimension']['geo']['category']; values=j['value']; status=j.get('status',{})
    rows=[dict(code=k,GEO=geo['label'][k],observed_2024=values.get(str(i)),flag=status.get(str(i),'')) for k,i in geo['index'].items()]
    obs=pd.DataFrame(rows); obs.to_csv(out/'observed_2024.csv',index=False)
    f=pd.read_csv(src/'12_SCOTT_FORECAST_2024_2030.csv'); f=f[(f.forecast_year==2024)&(f.last_observed_year==2023)]
    obs['GEO']=obs.GEO.replace({'Czech Republic':'Czechia','Turkey':'Türkiye','The Netherlands':'Netherlands'})
    m=f.merge(obs,on='GEO',how='left',validate='one_to_one'); m['error']=m.forecast_NEETRATE-m.observed_2024; m['covered']=((m.observed_2024>=m.lower_80)&(m.observed_2024<=m.upper_80)).where(m.observed_2024.notna()); m.to_csv(out/'ex_post_2024.csv',index=False)
    e=m.error.dropna(); print(m[m.GEO.eq('Italy')].to_string(index=False)); print(dict(N=len(e),ME=e.mean(),MAE=e.abs().mean(),RMSE=(e.pow(2).mean())**.5,coverage=m.covered.mean())); print('Missing:',m.loc[m.error.isna(),'GEO'].tolist())
