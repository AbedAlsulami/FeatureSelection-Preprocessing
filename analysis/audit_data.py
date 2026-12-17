"""Read-only dataset and split diagnostics. No research code executed and no model fitting.
Current sklearn splitter replay is only corroborative, not original membership proof."""
import argparse,ast,zipfile,io,json,hashlib
from pathlib import Path
import pandas as pd,numpy as np, sklearn
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
p=argparse.ArgumentParser();p.add_argument('--upload',type=Path,required=True);p.add_argument('--consolidated',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
f=pd.read_csv(a.consolidated,low_memory=False);f=f[f.scope=='main']
data=zipfile.ZipFile(a.upload/'PeerJ Datasets.zip');code=zipfile.ZipFile(a.upload/'PeerJ_TopK_10_Jupyter_Scripts.zip')
def clean_frame(x):
 x=x.copy().replace(['?',' ?','',' ','NA','N/A'],np.nan)
 for c in x:
  if x[c].dtype=='object':
   numeric=pd.to_numeric(x[c],errors='coerce')
   if numeric.notna().sum()==x[c].notna().sum():x[c]=numeric
 return x
summary=[];splitrows=[];cols=[];replay=[]
for n in sorted(code.namelist()):
 if not n.endswith('.py'):continue
 ds=Path(n).stem;t=ast.parse(code.read(n));c=next(ast.literal_eval(x.value) for x in t.body if isinstance(x,ast.Assign) and any(isinstance(j,ast.Name) and j.id=='DATASET_CONFIG' for j in x.targets))
 fname=c['file'].replace('(1)','');candidates=[x for x in data.namelist() if Path(x).name==fname]
 if not candidates and ds=='telco_churn':candidates=[x for x in data.namelist() if 'Telco' in x]
 assert len(candidates)==1;raw=data.read(candidates[0]);df=pd.read_csv(io.BytesIO(raw),low_memory=False)
 y=df[c['target']].to_numpy();positive=next(x for x in pd.unique(y) if str(x)==str(c['positive']));x=clean_frame(df.drop(columns=[c['target']]+c['exclude']))
 # use documented grouping normalization; distinguish exact cleaned predictors from transformed duplicates
 groups=pd.util.hash_pandas_object(x.fillna('__MISSING__').astype(str),index=False).to_numpy()
 group_df=pd.DataFrame({'group':groups,'y':y});sizes=group_df.groupby('group').size();conf=group_df.groupby('group').y.nunique()
 rec=f[f.dataset==ds];m1=rec[rec.method_id=='M1'];assert m1.n_selected.eq(len(x.columns)).all()
 for col in df.columns:
  if col==c['target']:kind='target'
  elif col in c['exclude']:kind='excluded'
  else:kind='eligible'
  v=clean_frame(df[[col]])[col];counts=v.nunique(dropna=True)
  low_card_perfect=False
  if kind=='eligible' and 1<counts<=20 and v.notna().all():
   g=pd.DataFrame({'v':v,'y':y}).groupby('v',dropna=False).y.nunique()
   low_card_perfect=bool(g.eq(1).all())
  cols.append(dict(dataset=ds,column=col,role=kind,missing=int(v.isna().sum()),distinct_nonmissing=int(counts),low_cardinality_perfect_target_mapping=low_card_perfect))
 overlap_folds=0;overlap_rows=0;size_ok=0; metric_ok={m:0 for m in ['M1','M2','M3','M6']};metric_bad={m:0 for m in metric_ok}
 for rep in range(100):
  split=StratifiedGroupKFold(n_splits=10,shuffle=True,random_state=rep) if c['group_duplicates'] else StratifiedKFold(n_splits=10,shuffle=True,random_state=rep)
  for fold,(tr,te) in enumerate(split.split(x,y,groups if c['group_duplicates'] else None)):
   overlap=int(np.isin(groups[te],groups[tr]).sum());overlap_folds+=overlap>0;overlap_rows+=overlap
   npos=int((y[te]==positive).sum());nneg=len(te)-npos
   rr=rec[(rec.repeat==rep)&(rec.outer_fold==fold)]
   is_size=bool(rr.n_train.eq(len(tr)).all() and rr.n_test.eq(len(te)).all());size_ok+=is_size
   for row in rr.itertuples():
    # Given replayed class counts, infer integer confusion counts from exported
    # rates. Checks consistency only, never reconstruct predictions.
    tp=round(row.sensitivity*npos);tn=round(row.specificity*nneg)
    acc=(tp+tn)/len(te);f1=2*tp/(2*tp+(npos-tp)+(nneg-tn)) if 2*tp+(npos-tp)+(nneg-tn) else 0
    ok=is_size and abs(tp-row.sensitivity*npos)<1e-7 and abs(tn-row.specificity*nneg)<1e-7 and abs(acc-row.accuracy)<1e-10 and abs(f1-row.f1)<1e-10
    metric_ok[row.method_id]+=ok;metric_bad[row.method_id]+=not ok
   splitrows.append(dict(dataset=ds,repeat=rep,fold=fold,train_rows=len(tr),test_rows=len(te),test_positive=npos,test_negative=nneg,duplicate_test_rows_with_train_match=overlap,recorded_sizes_match=is_size,replay_train_sha256=hashlib.sha256(np.asarray(tr,dtype='<i8').tobytes()).hexdigest(),replay_test_sha256=hashlib.sha256(np.asarray(te,dtype='<i8').tobytes()).hexdigest(),actual_membership_verified=False))
 summary.append(dict(dataset=ds,n=len(df),p=len(x.columns),positive_label=str(positive),positive_count=int((y==positive).sum()),negative_count=int((y!=positive).sum()),missing_cells=int(x.isna().sum().sum()),exact_cleaned_duplicate_rows=int(sizes[sizes>1].sum()),duplicate_groups=int((sizes>1).sum()),conflicting_label_groups=int((conf>1).sum()),group_duplicates_config=c['group_duplicates'],replay_overlapping_folds=overlap_folds,replay_overlapping_test_row_instances=overlap_rows,replay_sizes_match=size_ok))
 for m in metric_ok:replay.append(dict(dataset=ds,method_id=m,replay_confusion_compatible_folds=metric_ok[m],incompatible_folds=metric_bad[m],actual_membership_verified=False,local_sklearn_version=sklearn.__version__))
for name,rows in [('dataset_risk_audit.csv',summary),('predictor_inventory.csv',cols),('reconstructed_split_diagnostics.csv.gz',splitrows),('replay_metric_compatibility.csv',replay)]:pd.DataFrame(rows).to_csv(a.out/name,index=False)
print(pd.DataFrame(summary).to_string(index=False));print(pd.DataFrame(replay).groupby('dataset')[['replay_confusion_compatible_folds','incompatible_folds']].sum().to_string())
