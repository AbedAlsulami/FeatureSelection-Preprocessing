"""Split-only feasibility check for two priority datasets. No preprocessing or model fits.
Five fixed outer splits per dataset and all 10 corresponding inner splits."""
import argparse, ast, io, zipfile, json, warnings
from pathlib import Path
import pandas as pd,numpy as np,sklearn
from sklearn.model_selection import StratifiedGroupKFold
p=argparse.ArgumentParser();p.add_argument('--upload',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
top=zipfile.ZipFile(a.upload/'PeerJ_TopK_10_Jupyter_Scripts.zip');data=zipfile.ZipFile(a.upload/'PeerJ Datasets.zip')
keys=[(0,0),(1,1),(25,2),(50,5),(99,9)]
def clean(x):
 x=x.copy().replace(['?',' ?','',' ','NA','N/A'],np.nan)
 for c in x:
  if x[c].dtype=='object':
   v=pd.to_numeric(x[c],errors='coerce')
   if v.notna().sum()==x[c].notna().sum():x[c]=v
 return x
def row(ds,rep,fold,inner,tr,te,y,gr,pos):
 return dict(dataset=ds,repeat=rep,outer_fold=fold,inner_fold=inner,n_train=len(tr),n_test=len(te),train_pos=int((y[tr]==pos).sum()),train_neg=int((y[tr]!=pos).sum()),test_pos=int((y[te]==pos).sum()),test_neg=int((y[te]!=pos).sum()),overlap_rows=int(np.isin(gr[te],gr[tr]).sum()),both_classes_in_train_test=len(np.unique(y[tr]))==2 and len(np.unique(y[te]))==2)
rows=[]
for ds in ['spambase','cervical']:
 t=ast.parse(top.read(ds+'.py'));c=next(ast.literal_eval(x.value) for x in t.body if isinstance(x,ast.Assign) and any(isinstance(j,ast.Name) and j.id=='DATASET_CONFIG' for j in x.targets))
 n=[n for n in data.namelist() if Path(n).name==c['file'].replace('(1)','')];assert len(n)==1
 df=pd.read_csv(io.BytesIO(data.read(n[0])),low_memory=False);y=df[c['target']].to_numpy();pos=next(v for v in pd.unique(y) if str(v)==str(c['positive']));x=clean(df.drop(columns=[c['target']]+c['exclude']));gr=pd.util.hash_pandas_object(x.fillna('__MISSING__').astype(str),index=False).to_numpy()
 for rep,fold in keys:
  cv=StratifiedGroupKFold(n_splits=10,shuffle=True,random_state=rep);tr,te=list(cv.split(x,y,gr))[fold]
  rows.append(row(ds,rep,fold,-1,tr,te,y,gr,pos))
  for k,(it,iv) in enumerate(StratifiedGroupKFold(n_splits=10,shuffle=True,random_state=rep).split(x.iloc[tr],y[tr],gr[tr])):
   rows.append(row(ds,rep,fold,k,tr[it],tr[iv],y,gr,pos))
 print(ds,flush=True)
r=pd.DataFrame(rows);r.to_csv(a.out/'grouped_split_feasibility.csv',index=False)
print(r.groupby(['dataset',r.inner_fold.eq(-1).rename('outer')]).agg(rows=('repeat','size'),minimum_test_positive=('test_pos','min'),minimum_test_negative=('test_neg','min'),overlap=('overlap_rows','sum'),both_classes=('both_classes_in_train_test','sum')).to_string())
