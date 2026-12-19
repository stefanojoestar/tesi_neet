import pandas as pd,numpy as np
from pathlib import Path
import sys
p=Path(sys.argv[1]); d=pd.read_excel(p,sheet_name='Panel'); d=d[d.YEAR.between(2007,2023)].copy()
groups={'LABOUR':['UNEMP','INAC','OVQ'],'EDUCATION':['DROPOUT','TERED'],'MATERIAL':['AROPE','HOUSE','GINI','GDP'],'SOCIAL':['FAMEXP','INTERNET']}
v=sum(groups.values(),[]); z=(d[v]-d[v].mean())/d[v].std(); z[['TERED','GDP','FAMEXP','INTERNET']]*=-1
for name,vs in groups.items(): d[name]=z[vs].mean(axis=1).where(z[vs].count(axis=1)>=({'MATERIAL':3}.get(name,2)))
d['original']=d[list(groups)].mean(axis=1,skipna=False); d['LABOUR_no']=z[['UNEMP','OVQ']].mean(axis=1,skipna=False); d['no_INAC']=d[['LABOUR_no','EDUCATION','MATERIAL','SOCIAL']].mean(axis=1,skipna=False)
rows=[]
for sample,f in [('available',d),('common',d.dropna(subset=['original','no_INAC','NEETRATE']))]:
 for col in ['original','no_INAC']:
  a=f[[col,'NEETRATE']].dropna(); rows.append(dict(sample=sample,index=col,n=len(a),pearson=a.corr().iloc[0,1],spearman=a.corr(method='spearman').iloc[0,1]))
print(pd.DataFrame(rows).to_string(index=False)); print(d[['original','no_INAC']].count()); print('rank',d[['original','no_INAC']].corr(method='spearman').iloc[0,1]); print('2023',d[d.YEAR==2023][['original','no_INAC']].count())
# PCA on complete cases, risk-oriented pooled correlation matrix, descriptive all components
x=z.dropna(); x=(x-x.mean())/x.std(); eig,vec=np.linalg.eigh(x.corr()); eig=eig[::-1]; vec=vec[:,::-1]; load=vec*np.sqrt(eig); print('PCA',len(x),eig); print(pd.DataFrame(load[:,:4],index=v).round(3));
out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(out/'correlations.csv',index=False); d[['GEO','YEAR','NEETRATE','original','no_INAC']].to_csv(out/'scores.csv',index=False); pd.DataFrame(load,index=v,columns=[f'PC{i+1}' for i in range(len(v))]).to_csv(out/'pca_loadings.csv'); pd.DataFrame({'eigenvalue':eig,'variance_share':eig/len(v)}).to_csv(out/'pca_eigenvalues.csv',index=False)
# Descriptive varimax of four Kaiser-retained components; not confirmatory validation.
L=load[:,:4]; R=np.eye(4)
for _ in range(500):
 B=L@R; u,s,vt=np.linalg.svd(L.T@(B**3-B@np.diag(np.sum(B**2,axis=0))/len(v))); new=u@vt
 if np.linalg.norm(new-R)<1e-8: R=new; break
 R=new
rot=L@R; rot*=np.where(rot[np.argmax(abs(rot),axis=0),np.arange(4)]<0,-1,1)
print('rotated',pd.DataFrame(rot,index=v).round(3)); print('variance',eig[:4].sum()/len(v)); pd.DataFrame(rot,index=v,columns=['RC1','RC2','RC3','RC4']).to_csv(out/'pca_varimax.csv')
common=d.dropna(subset=['original','no_INAC']); ranks=common.groupby('YEAR').apply(lambda f:f.original.corr(f.no_INAC,method='spearman')); ranks.to_csv(out/'annual_rank_correlations.csv',header=['spearman']); print(ranks)
