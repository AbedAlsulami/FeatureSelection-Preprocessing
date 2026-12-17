"""Independent class-label, metric aggregation and integer-confusion compatibility audit.
No prediction reconstruction, no fits, no historical membership authentication."""
import argparse, csv, gzip, hashlib, io, json, math, statistics as st, zipfile
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
p=argparse.ArgumentParser();p.add_argument('--folds',type=Path,required=True);p.add_argument('--datasets',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('analysis/data'));a=p.parse_args();D=a.out
def read(n):
 with (D/n).open() as f:return list(csv.DictReader(f))
def write(n,rows):
 with (D/n).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
met=['accuracy','sensitivity','specificity','f1','auc','balanced_accuracy']; methods=['M1','M2','M3','M6'];checks=[]
def ck(key,f,old,new):
 ok=math.isclose(float(old),float(new),abs_tol=2e-12,rel_tol=1e-10) if isinstance(new,(int,float)) else str(old)==str(new)
 checks.append(dict(key=key,field=f,stored=old,recomputed=new,match=ok))
ref={(r['dataset'],r['method_id']):r for r in read('class_imbalance.csv')}
hashes={r['dataset']:r for r in read('dataset_hashes.csv')}
cl={}
with zipfile.ZipFile(a.datasets) as z:
 for d,h in sorted(hashes.items()):
  r=ref[d,'M1']; raw=z.read(h['member']);assert hashlib.sha256(raw).hexdigest()==h['sha256']
  y=pd.read_csv(io.BytesIO(raw),usecols=[r['target']])[r['target']]
  assert not y.isna().any()
  c=Counter(map(str,y));assert set(c)=={r['positive_label'],r['negative_label']}
  P,N=c[r['positive_label']],c[r['negative_label']]
  assert P>0 and N>0
  cl[d]=dict(n=P+N,positive_count=P,negative_count=N,imbalance_ratio=max(P,N)/min(P,N),majority_accuracy=max(P,N)/(P+N))
  for m in methods:
   for k,v in cl[d].items():ck(d+'|'+m,k,ref[d,m][k],v)
g=defaultdict(dict);keys={(r,f) for r in range(100) for f in range(10)}
with gzip.open(a.folds,'rt') as f:
 for r in csv.DictReader(f):
  if r['scope']!='main':continue
  d,m=r['dataset'],r['method_id'];key=int(r['repeat']),int(r['outer_fold']);assert key not in g[d,m]
  v=tuple(float(r[t]) for t in met)
  assert all(0<=x<=1 for x in v) and math.isclose(v[-1],(v[1]+v[2])/2,abs_tol=1e-14)
  n=int(r['n_test']); assert n+int(r['n_train'])==cl[d]['n']
  g[d,m][key]=(n,v)
assert len(g)==40 and all(set(q)==keys for q in g.values())
# Enumerate every feasible positive-class support. Adopt recorded zero_division=0.
# Counts need to fit accuracy, both recalls and positive-class F1, not AUC.
@lru_cache(maxsize=None)
def candidates(n,acc,se,sp,f1):
 P=np.arange(n+1,dtype=np.int64);N=n-P
 TP=np.rint(se*P).astype(np.int64);TN=np.rint(sp*N).astype(np.int64)
 FN=P-TP;FP=N-TN;den=2*TP+FP+FN
 s=np.divide(TP,P,out=np.zeros(n+1),where=P>0)
 t=np.divide(TN,N,out=np.zeros(n+1),where=N>0)
 f=np.divide(2*TP,den,out=np.zeros(n+1),where=den>0)
 ok=(np.abs((TP+TN)/n-acc)<=1e-10)&(np.abs(s-se)<=1e-10)&(np.abs(t-sp)<=1e-10)&(np.abs(f-f1)<=1e-10)
 return tuple((int(P[i]),int(TP[i]),int(TN[i])) for i in np.where(ok)[0])
summary=[];supports=[];exceptions=[];mean={};zero=1e-12
for (d,m),q in sorted(g.items()):
 v=[x[1] for x in q.values()];means={t:st.mean(x[j] for x in v) for j,t in enumerate(met)};mean[d,m]=means
 for t,x in means.items():ck(d+'|'+m,t,ref[d,m][t],x)
 posmin=cl[d]['positive_count']<cl[d]['negative_count'];minoridx=1 if posmin else 2;majoridx=2 if posmin else 1
 unique=[];cnt=Counter()
 for key,(n,x) in sorted(q.items()):
  c=candidates(n,*x[:4]);cnt['unique' if len(c)==1 else 'ambiguous' if c else 'incompatible']+=1
  if len(c)!=1:exceptions.append(dict(dataset=d,method_id=m,repeat=key[0],outer_fold=key[1],n_test=n,candidate_count=len(c)))
  if len(c)==1:
   P,TP,TN=c[0];N=n-P;FP=N-TN;FN=P-TP;unique.append((n,P,TP,TN));cnt['absent_class']+=int(P==0 or N==0)
   cnt['constant_positive']+=int(TP+FP==n);cnt['constant_negative']+=int(TP+FP==0)
   supports.append(dict(dataset=d,method_id=m,repeat=key[0],outer_fold=key[1],test_n=n,test_positive=P,test_negative=N,tp=TP,tn=TN,fp=FP,fn=FN))
 row=dict(dataset=d,method_id=m,minority_label=ref[d,m]['positive_label' if posmin else 'negative_label'],minority_fraction=min(cl[d]['positive_count'],cl[d]['negative_count'])/cl[d]['n'],majority_accuracy=cl[d]['majority_accuracy'],**means)
 row.update(minority_recall=means[met[minoridx]],majority_recall=means[met[majoridx]],recall_gap=means[met[majoridx]]-means[met[minoridx]],accuracy_minus_balanced=means['accuracy']-means['balanced_accuracy'],accuracy_minus_raw_majority=means['accuracy']-cl[d]['majority_accuracy'],auc_minus_balanced=means['auc']-means['balanced_accuracy'],zero_minority_recall_folds=sum(x[minoridx]<=zero for x in v),zero_positive_recall_folds=sum(x[1]<=zero for x in v),zero_negative_recall_folds=sum(x[2]<=zero for x in v),balanced_at_or_below_half_folds=sum(x[5]<=0.5+zero for x in v),unique_confusion_folds=cnt['unique'],ambiguous_folds=cnt['ambiguous'],incompatible_folds=cnt['incompatible'],absent_class_unique_folds=cnt['absent_class'],constant_positive_unique_folds=cnt['constant_positive'],constant_negative_unique_folds=cnt['constant_negative'])
 if len(unique)==1000:
  negf=[];mac=[];maj=[];posrate=[]
  for n,P,TP,TN in unique:
   FP=n-P-TN;FN=P-TP
   fpos=2*TP/(2*TP+FP+FN) if 2*TP+FP+FN else 0
   fneg=2*TN/(2*TN+FP+FN) if 2*TN+FP+FN else 0
   negf.append(fneg);mac.append((fpos+fneg)/2);maj.append(max(P,n-P)/n);posrate.append((TP+FP)/n)
  row.update(mean_negative_f1=st.mean(negf),mean_macro_f1=st.mean(mac),mean_fold_majority_reference=st.mean(maj),mean_predicted_positive_fraction=st.mean(posrate))
 else:row.update(mean_negative_f1=None,mean_macro_f1=None,mean_fold_majority_reference=None,mean_predicted_positive_fraction=None)
 summary.append(row)
# Compare unique compatible class-support counts across methods, independently of membership.
ss=defaultdict(dict)
for r in supports:ss[r['dataset'],r['repeat'],r['outer_fold']][r['method_id']]=(r['test_n'],r['test_positive'])
support_all=sum(len(x)==4 for x in ss.values());support_disagree=sum(len(set(x.values()))>1 for x in ss.values())
repeat_checks=[]
for d in sorted(cl):
 for m in methods:
  for rep in range(100):
   rs=[ss.get((d,rep,f),{}).get(m) for f in range(10)]
   if any(x is None for x in rs):continue
   repeat_checks.append(dict(dataset=d,method_id=m,repeat=rep,total_n=sum(x[0] for x in rs),total_positive=sum(x[1] for x in rs),matches_raw_counts=(sum(x[0] for x in rs)==cl[d]['n'] and sum(x[1] for x in rs)==cl[d]['positive_count'])))
assoc=[];ds=sorted(cl)
for r in read('imbalance_exploratory_associations.csv'):
 m=r['comparator'];t=r['outcome'];rho=float(spearmanr([cl[d]['imbalance_ratio'] for d in ds],[mean[d,'M6'][t]-mean[d,m][t] for d in ds]).statistic);ck(m+'|'+t,'spearman_rho',r['spearman_rho'],rho);assoc.append(dict(comparator=m,metric=t,n_datasets=len(ds),spearman_rho=rho))
write('rsa13_field_checks.csv',checks);write('rsa13_class_performance.csv',summary);write('rsa13_repeat_support_checks.csv',repeat_checks);write('rsa13_associations.csv',assoc)
if exceptions:write('rsa13_confusion_exceptions.csv',exceptions)
pf=[r for r in summary if r['method_id']=='M6']
result=dict(records=40000,configurations=40,raw_datasets_verified=len(cl),input_sha256=hashlib.sha256(a.folds.read_bytes()).hexdigest(),datasets_zip_sha256=hashlib.sha256(a.datasets.read_bytes()).hexdigest(),field_checks=len(checks),field_mismatches=sum(not r['match'] for r in checks),unique_confusion_folds=len(supports),ambiguous_folds=sum(r['ambiguous_folds'] for r in summary),incompatible_folds=sum(r['incompatible_folds'] for r in summary),all_method_unique_support_keys=support_all,unique_support_disagreement_keys=support_disagree,repeat_support_checks=len(repeat_checks),repeat_support_mismatches=sum(not r['matches_raw_counts'] for r in repeat_checks),pf_mean_minority_recall=st.mean(r['minority_recall'] for r in pf),pf_mean_majority_recall=st.mean(r['majority_recall'] for r in pf),pf_zero_minority_recall_folds=sum(r['zero_minority_recall_folds'] for r in pf),training_runs=0,historical_membership_verified=False)
(D/'rsa13_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
assert result['field_mismatches']==0
