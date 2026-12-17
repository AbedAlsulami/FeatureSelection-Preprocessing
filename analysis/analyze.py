"""Exploratory retrospective analysis of consolidated results, no model fits."""
import argparse,json,hashlib
from pathlib import Path
from itertools import product
import numpy as np,pandas as pd
from scipy import stats
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
metrics=['accuracy','sensitivity','specificity','f1','auc','balanced_accuracy']
methods=['M1','M2','M3','M6']; comps=methods[:-1];tol=1e-12
def holm(p):
 p=np.asarray(p,float); out=np.full(len(p),np.nan); valid=np.flatnonzero(np.isfinite(p)); order=valid[np.argsort(p[valid],kind='stable')]
 # Entire prespecified family counts, even if a statistic is undefined.
 out[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(order)))*p[order]));return out
def save(df,n):df.to_csv(a.out/n,index=False)
f=pd.read_csv(a.input,low_memory=False);f=f[f.scope=='main'].copy();assert len(f)==40000
keys=['repeat','outer_fold']; assert not f.duplicated(['dataset','method_id']+keys).any()
r=f.groupby(['dataset','method_id','repeat'])[metrics].mean().reset_index()
desc=r.groupby(['dataset','method_id'])[metrics].agg(['mean','std','min','max']).reset_index()
desc.columns=['_'.join(str(v) for v in c if v) for c in desc.columns];save(desc,'repeat_descriptives.csv')
mean=f.groupby(['dataset','method_id'])[metrics].mean().reset_index();save(mean,'dataset_means.csv')
fold_tests=[]
for ds,g in f.groupby('dataset'):
 pf=g[g.method_id=='M6'].set_index(keys).sort_index()
 for m in comps:
  c=g[g.method_id==m].set_index(keys).sort_index();assert pf.index.equals(c.index)
  assert pf[['n_train','n_test']].equals(c[['n_train','n_test']])
  ratio=float((pf.n_test/pf.n_train).mean());n=len(pf)
  for met in metrics:
   d=(pf[met]-c[met]).to_numpy(); mu=float(d.mean());sd=float(d.std(ddof=1));se=np.sqrt((1/n+ratio)*sd**2)
   if sd<=tol:
    # Numerically identical folds: descriptive equality, no t statistic;
    # p=1 for zero differences, undefined nonzero constant variance.
    pv=1. if abs(mu)<=tol else np.nan;t=np.nan;lo=hi=mu if abs(mu)<=tol else np.nan;dz=np.nan; status='identical_observed' if abs(mu)<=tol else 'zero_variance_nonzero'
   else:
    t=mu/se;pv=2*stats.t.sf(abs(t),n-1);q=stats.t.ppf(.975,n-1);lo=mu-q*se;hi=mu+q*se;dz=mu/sd;status='conditional_on_exact_pairing'
   fold_tests.append(dict(dataset=ds,comparator=m,metric=met,n_pairs=n,mean_diff=mu,sd_fold_diff=sd,mean_test_train_ratio=ratio,corrected_se=se,ci95_low=lo,ci95_high=hi,t_corrected=t,p_raw=pv,fold_dz_descriptive=dz,win_folds=int((d>tol).sum()),tie_folds=int((abs(d)<=tol).sum()),loss_folds=int((d< -tol).sum()),status=status,exact_membership_verified=False))
ft=pd.DataFrame(fold_tests);ft['p_holm_180']=holm(ft.p_raw);save(ft,'conditional_corrected_fold_tests.csv')
ranks=[];omnibus=[];cross=[];rng=np.random.default_rng(20261217);B=50000
for met in metrics:
 w=mean.pivot(index='dataset',columns='method_id',values=met)[methods].round(12)
 rank=w.rank(axis=1,ascending=False,method='average')
 for m in methods:ranks.append({'metric':met,'method_id':m,'mean_rank':rank[m].mean(),'mean_score':w[m].mean(),'n_datasets':len(w)})
 # Friedman statistic with tie correction: use random label permutation
 # per dataset, rank-sums squared monotone in statistic; conditioning on ties.
 rr=rank.to_numpy();observed=np.sum((rr.sum(axis=0)-len(w)*(len(methods)+1)/2)**2)
 if observed==0: perm_p=1.
 else:
  count=0
  for i in range(0,B,1000):
   num=min(1000,B-i); idx=np.argsort(rng.random((num,*rr.shape)),axis=2)
   pr=np.take_along_axis(np.broadcast_to(rr,(num,*rr.shape)),idx,axis=2)
   stat=np.sum((pr.sum(axis=1)-len(w)*(len(methods)+1)/2)**2,axis=1)
   count+=int((stat>=observed-tol).sum())
  perm_p=(count+1)/(B+1)
 st,p_asym=stats.friedmanchisquare(*[w[m] for m in methods])
 omnibus.append({'metric':met,'friedman_chi2':st,'p_asymptotic':p_asym,'p_mc_permutation':perm_p,'permutations':B})
 for m in comps:
  d=(w.M6-w[m]).to_numpy();nonzero=d[np.abs(d)>tol]; n=len(d)
  # Exact signed-rank randomization conditional on observed magnitudes.
  if len(nonzero):
   ar=stats.rankdata(abs(nonzero)); ob=abs(np.sum(np.sign(nonzero)*ar)); signs=np.array(list(product([-1,1],repeat=len(nonzero))))
   pv=np.mean(abs(signs@ar)>=ob-tol);rb=float(np.sum(np.sign(nonzero)*ar)/ar.sum())
  else:pv=1.;rb=0.
  sd=d.std(ddof=1);se=sd/np.sqrt(n);q=stats.t.ppf(.975,n-1)
  cross.append({'metric':met,'comparator':m,'n_datasets':n,'mean_diff':d.mean(),'median_diff':np.median(d),'sd_dataset_diff':sd,'ci95_t_low_exploratory':d.mean()-q*se,'ci95_t_high_exploratory':d.mean()+q*se,'signed_rank_p_exact':pv,'rank_biserial':rb,'wins':int((d>tol).sum()),'ties':int((abs(d)<=tol).sum()),'losses':int((d< -tol).sum())})
om=pd.DataFrame(omnibus);om['p_holm_6']=holm(om.p_mc_permutation);save(om,'friedman_omnibus.csv')
cr=pd.DataFrame(cross);cr['p_holm_18']=holm(cr.signed_rank_p_exact);save(cr,'dataset_level_contrasts.csv');save(pd.DataFrame(ranks),'average_ranks.csv')
summary={'n_main_folds':len(f),'n_datasets':int(f.dataset.nunique()),'n_within_dataset_tests':len(ft),'within_holm_lt_05_conditional':int((ft.p_holm_180<.05).sum()),'within_holm_favors_PF':int(((ft.p_holm_180<.05)&(ft.mean_diff>tol)).sum()),'within_holm_favors_comparator':int(((ft.p_holm_180<.05)&(ft.mean_diff< -tol)).sum()),'cross_tests':len(cr),'cross_holm_lt_05':int((cr.p_holm_18<.05).sum()),'omnibus_holm_lt_05':int((om.p_holm_6<.05).sum()),'input_sha256':hashlib.sha256(a.input.read_bytes()).hexdigest(),'exact_fold_membership_verified':False,'training_runs':0}
(a.out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
