"""Retrospective RSA04. Reads archives; no model training or source mutation."""
import argparse,ast,collections,hashlib,io,itertools,json,math,zipfile
from pathlib import Path
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('--consolidated',type=Path,required=True);p.add_argument('--upload',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
metrics=['accuracy','sensitivity','specificity','f1','auc','balanced_accuracy']
f=pd.read_csv(a.consolidated,low_memory=False);assert len(f)==109000
f['features']=f.selected_features.map(lambda s:frozenset(json.loads(s)))
for _,r in f.iterrows():assert len(r.features)==r.n_selected
main=f[f.scope=='main'];universe={d:set.union(*(set(s) for s in g.features)) for d,g in main[main.method_id=='M1'].groupby('dataset')}
assert len(universe)==10
s=f[f.method_id!='M1'].copy();s['k']=s.k.astype(int);assert len(s)==99000
def save(rows,name):pd.DataFrame(rows).to_csv(a.out/name,index=False)
def jacc(x,y):return len(x&y)/len(x|y)
def within_jaccard(c):
 n=sum(c.values()); den=n*(n-1)//2
 if not den:return np.nan
 # Unique subset counts avoid materializing every fold pair.
 num=sum(v*(v-1)//2 for v in c.values())
 num+=sum(c[x]*c[y]*jacc(x,y) for x,y in itertools.combinations(c,2))
 return num/den
frequency=[];stable=[];between=[];conditional=[];param=[];joint=[];psummary=[];kmetrics=[]
for (d,k,m),g in s.groupby(['dataset','k','method_id']):
 U=universe[d];assert all(x<=U for x in g.features);n=len(g);assert g.n_selected.eq(k).all()
 counts=collections.Counter(x for fs in g.features for x in fs);assert sum(counts.values())==n*k
 for col in sorted(U):frequency.append(dict(dataset=d,k=k,method_id=m,feature=col,count=counts[col],frequency=counts[col]/n))
 c=collections.Counter(g.features);pcount=len(U);min_inter=max(0,2*k-pcount);min_j=min_inter/(2*k-min_inter)
 stable.append(dict(dataset=d,k=k,method_id=m,n_folds=n,p=pcount,k_over_p=k/pcount,distinct_subsets=len(c),modal_subset_freq=max(c.values())/n,mean_within_jaccard=within_jaccard(c),minimum_possible_jaccard=min_j,all_features=(k==pcount)))
 for met in metrics:kmetrics.append(dict(dataset=d,k=k,method_id=m,metric=met,mean=g[met].mean()))
 if m=='M6':
  assert g[['alpha','beta','gamma']].notna().all().all()
  for par in ['alpha','beta','gamma']:
   vc=g[par].value_counts()
   for value,count in vc.items():param.append(dict(dataset=d,k=k,parameter=par,value=value,count=count,frequency=count/n))
   psummary.append(dict(dataset=d,k=k,parameter=par,unique_values=len(vc),mode=vc.idxmax(),mode_fraction=vc.max()/n,entropy_bits=-sum((vc/n)*np.log2(vc/n)),minimum=g[par].min(),maximum=g[par].max()))
  for combo,count in g[['alpha','beta','gamma']].value_counts().items():joint.append(dict(dataset=d,k=k,alpha=combo[0],beta=combo[1],gamma=combo[2],count=count,frequency=count/n))
for (d,k),g in s.groupby(['dataset','k']):
 pf=g[g.method_id=='M6'].set_index(['repeat','outer_fold']).sort_index()
 for m in ['M2','M3']:
  b=g[g.method_id==m].set_index(['repeat','outer_fold']).sort_index();assert pf.index.equals(b.index)
  sim=np.array([jacc(x,y) for x,y in zip(pf.features,b.features)])
  diff=np.array([x!=y for x,y in zip(pf.features,b.features)])
  between.append(dict(dataset=d,k=k,comparator=m,n_folds=len(sim),mean_jaccard=sim.mean(),identical_subset_fraction=(~diff).mean(),different_subset_count=int(diff.sum()),p=len(universe[d]),k_over_p=k/len(universe[d])))
  for met in metrics:
   delta=(pf[met]-b[met]).to_numpy()
   for label,mask in [('same_subset',~diff),('different_subset',diff)]:
    conditional.append(dict(dataset=d,k=k,comparator=m,metric=met,subset_group=label,n=int(mask.sum()),mean_pf_minus_comparator=float(delta[mask].mean()) if mask.any() else np.nan))
save(frequency,'feature_frequencies.csv');save(stable,'within_method_stability.csv');save(between,'between_method_overlap.csv');save(conditional,'conditional_metric_differences.csv');save(param,'parameter_marginals.csv');save(joint,'parameter_joint_distribution.csv');save(psummary,'parameter_summary.csv');save(kmetrics,'k_sensitivity.csv')
# Source of timing: all-method archive only, no cross-archive timing comparisons.
timing=[]; z=zipfile.ZipFile(a.upload/'results_all method.zip');assert z.testzip() is None
for n in z.namelist():
 if not n.endswith('.xlsx'):continue
 method=n.split('/')[0].replace('results_','');d=Path(n).name.split('_'+method+'_')[0];mid={'naive':'M1','entropy':'M2','gini':'M3','proposed':'M6'}[method]
 q=pd.read_excel(io.BytesIO(z.read(n)),sheet_name='Outer_Folds').sort_values(['repeat','outer_fold']).reset_index(drop=True);r=main[(main.dataset==d)&(main.method_id==mid)].sort_values(['repeat','outer_fold']).reset_index(drop=True)
 assert q[['repeat','outer_fold']].equals(r[['repeat','outer_fold']]);assert np.allclose(q[metrics[:-1]],r[metrics[:-1]],atol=1e-12,rtol=0)
 t=q.elapsed_seconds;assert t.notna().all() and (t>=0).all()
 timing.append(dict(dataset=d,method_id=mid,source=n,n_folds=len(t),total_seconds=t.sum(),mean_seconds=t.mean(),median_seconds=t.median(),q25=t.quantile(.25),q75=t.quantile(.75),inner_accuracy_nonmissing=q.inner_accuracy.notna().sum()))
save(timing,'main_runtime.csv')
# Raw data class audit using static target definitions, no transforms/fit.
dzip=zipfile.ZipFile(a.upload/'PeerJ Datasets.zip');czip=zipfile.ZipFile(a.upload/'PeerJ_TopK_10_Jupyter_Scripts.zip');imb=[]
for n in sorted(czip.namelist()):
 if not n.endswith('.py'):continue
 ds=Path(n).stem;t=ast.parse(czip.read(n));c=next(ast.literal_eval(x.value) for x in t.body if isinstance(x,ast.Assign) and any(isinstance(j,ast.Name) and j.id=='DATASET_CONFIG' for j in x.targets))
 fname=c['file'].replace('(1)','');names=[x for x in dzip.namelist() if Path(x).name==fname]
 if not names and ds=='telco_churn':names=[x for x in dzip.namelist() if 'Telco' in x]
 assert len(names)==1;raw=dzip.read(names[0]);df=pd.read_csv(io.BytesIO(raw),low_memory=False);y=df[c['target']]
 counts=y.value_counts(dropna=False).to_dict();assert not y.isna().any() and len(counts)==2
 positive=next(v for v in counts if str(v)==str(c['positive']));negative=next(v for v in counts if v!=positive)
 np_,nn=counts[positive],counts[negative];assert len(universe[ds])==len(df.columns)-1-len(c['exclude'])
 for mid,g in main[main.dataset==ds].groupby('method_id'):
  imb.append(dict(dataset=ds,source=names[0],target=c['target'],positive_label=str(positive),negative_label=str(negative),n=len(df),positive_count=np_,negative_count=nn,imbalance_ratio=max(np_,nn)/min(np_,nn),majority_accuracy=max(np_,nn)/len(df),method_id=mid,**{met:g[met].mean() for met in metrics}))
save(imb,'class_imbalance.csv')
# Aggregate results without weighting every fold as independent.
b=pd.DataFrame(between);q=pd.DataFrame(stable);kdf=pd.DataFrame(kmetrics);t=pd.DataFrame(timing);par=pd.DataFrame(param);ib=pd.DataFrame(imb)
summary={'folds_total':len(f),'selector_folds':len(s),'main_folds':len(main),'feature_frequency_rows':len(frequency),'within_configs':len(stable),'between_configs':len(between),'PF_parameter_rows':int((s.method_id=='M6').sum()),'between_all_k':b.groupby('comparator')[['mean_jaccard','identical_subset_fraction']].mean().to_dict('index'),'between_k10':b[b.k==10].groupby('comparator')[['mean_jaccard','identical_subset_fraction']].mean().to_dict('index'),'main_runtime_total_seconds':t.groupby('method_id').total_seconds.sum().to_dict(),'gamma_values':sorted(par[par.parameter=='gamma'].value.unique().tolist()),'gamma_tuned':False,'main_pf_zero_class_recall_datasets':ib[(ib.method_id=='M6')&((ib.sensitivity<1e-12)|(ib.specificity<1e-12))].dataset.tolist(),'training_runs':0}
(a.out/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
