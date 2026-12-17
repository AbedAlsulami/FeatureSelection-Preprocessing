"""New descriptive analyses from the RSA02 consolidated fold file and RSA04 CSVs.
No model fit or historical source changes. Run from the project root:
python analysis/decision_extensions.py --folds /path/to/all_outer_folds.csv.gz
"""
import argparse, pathlib, json
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--folds',required=True);a=p.parse_args()
out=pathlib.Path('analysis/data'); tables=pathlib.Path('tables'); figs=pathlib.Path('figures')
def read(n): return pd.read_csv(out/(n+'.csv'))
def save(df,n): df.to_csv(out/(n+'.csv'),index=False)
f=pd.read_csv(a.folds,low_memory=False);assert len(f)==109000
main=f[f.scope.eq('main')];assert len(main)==40000
metrics=['accuracy','sensitivity','specificity','f1','auc','balanced_accuracy']
desc=main.groupby(['dataset','method_id'])[metrics].agg(['mean','std','median',lambda x:x.quantile(.25),lambda x:x.quantile(.75),'min','max'])
desc.columns=[f'{m}_{s.replace("<lambda_0>","q25").replace("<lambda_1>","q75")}' for m,s in desc.columns];save(desc.reset_index(),'descriptive_fold_statistics')
freq=read('feature_frequencies'); st=read('within_method_stability')
# Sum over unordered fold pairs of intersection cardinality equals sum_j C(count_j,2).
ks=[]
for (d,k,m),g in freq.groupby(['dataset','k','method_id']):
    row=st[(st.dataset==d)&(st.k==k)&(st.method_id==m)].iloc[0]
    n=int(row.n_folds); dim=int(row.p)
    assert len(g)==dim and g['count'].sum()==n*k
    mi=float((g['count']*(g['count']-1)).sum()/(n*(n-1)))
    ki=(mi-k*k/dim)/(k-k*k/dim) if 0<k<dim else np.nan
    ks.append(dict(dataset=d,k=k,method_id=m,p=dim,n=n,mean_intersection=mi,mean_kuncheva=ki,mean_jaccard=row.mean_within_jaccard))
ks=pd.DataFrame(ks);save(ks,'chance_corrected_stability')
param=read('parameter_marginals')
ps=[]
for (d,k,par),g in param.groupby(['dataset','k','parameter']):
    prob=g['count']/g['count'].sum()
    en=max(0.,float(-(prob*np.log2(prob)).sum()/3)) if par!='gamma' else np.nan
    values=g.value
    minv=.01;maxv=.5 if par=='beta' else 1.
    ps.append(dict(dataset=d,k=k,parameter=par,normalized_entropy=en,stability_index=1-en if par!='gamma' else np.nan,lower_fraction=g.loc[np.isclose(values,minv),'frequency'].sum(),upper_fraction=g.loc[np.isclose(values,maxv),'frequency'].sum()))
ps=pd.DataFrame(ps);save(ps,'parameter_entropy_boundary')
pm=read('dataset_means'); base=pm[pm.method_id.eq('M1')].set_index('dataset')
s=read('k_sensitivity'); dim=st[['dataset','p']].drop_duplicates().set_index('dataset').p
s['p']=s.dataset.map(dim);s['feature_reduction']=1-s.k/s.p
s['baseline_mean']=[base.loc[d,met] for d,met in zip(s.dataset,s.metric)]
s['delta_vs_all']=s['mean']-s.baseline_mean;s['retention_ratio']=s['mean']/s.baseline_mean.where(s.baseline_mean>0)
s['pareto_within_method']=False
for (d,m,met),g in s.groupby(['dataset','method_id','metric']):
    for i,r in g.iterrows():
        dominated=((g.k<=r.k)&(g['mean']>=r['mean'])&((g.k<r.k)|(g['mean']>r['mean']))).any()
        s.loc[i,'pareto_within_method']=not dominated
save(s,'budget_reduction_retention_pareto')
# Exploratory associations at dataset level only (N=10); no hypothesis p-values.
ib=read('class_imbalance'); pf=ib[ib.method_id.eq('M6')].set_index('dataset')
assoc=[]
for met in metrics:
    for m in ['M1','M2','M3']:
        b=ib[ib.method_id.eq(m)].set_index('dataset')
        diff=pf[met]-b[met]
        assoc.append(dict(variable='imbalance_ratio',outcome=met,comparator=m,n=len(diff),spearman_rho=spearmanr(pf.imbalance_ratio,diff,nan_policy='omit').statistic))
save(pd.DataFrame(assoc),'imbalance_exploratory_associations')
# Joint distribution at primary budget, normalized by dataset and expressed as counts.
joint=read('parameter_joint_distribution'); j=joint[joint.k.eq(10)].groupby(['alpha','beta'])['count'].sum().unstack(fill_value=0)
av=[.01,.1,.25,.5,.75,.9,.95,1.];bv=[.01,.1,.2,.25,.3,.35,.45,.5];j=j.reindex(index=av,columns=bv,fill_value=0);assert j.to_numpy().sum()==10000
plt.rcParams.update({'font.size':10,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(6.6,4.3));im=ax.imshow(j/100,aspect='auto',cmap='Blues');ax.set_xticks(range(8),[str(v) for v in bv]);ax.set_yticks(range(8),[str(v) for v in av]);ax.set(xlabel='Beta',ylabel='Alpha')
for i in range(8):
 for ii in range(8):
    v=j.iloc[i,ii]/100
    if v>0:ax.text(ii,i,f'{v:.1f}',ha='center',va='center',color='white' if v>40 else 'black',fontsize=8)
fig.colorbar(im,ax=ax,label='Selection frequency (%)');fig.tight_layout();fig.savefig(figs/'F05_joint_parameters_k10.pdf');plt.close(fig)
c=read('dataset_level_contrasts'); z=c[c.metric.eq('auc')].set_index('comparator').loc[['M1','M2','M3']]
fig,ax=plt.subplots(figsize=(6.5,3.0));x=z.mean_diff.to_numpy()*100; lo=z.ci95_t_low_exploratory.to_numpy()*100;hi=z.ci95_t_high_exploratory.to_numpy()*100
ax.errorbar(x,[2,1,0],xerr=[x-lo,hi-x],fmt='o',color='#21618c',capsize=4);ax.axvline(0,ls='--',color='gray');ax.set_yticks([2,1,0],['PF - All features','PF - Entropy','PF - Gini']);ax.set_xlabel('Mean paired AUC difference (percentage points)');ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(figs/'F06_auc_contrasts.pdf');plt.close(fig)
# Write primary descriptive table supporting all AD14-16 claims.
k10=ks[ks.k.eq(10)]
p10=ps[(ps.k.eq(10))&(ps.parameter.ne('gamma'))].pivot(index='dataset',columns='parameter',values='normalized_entropy')
ds=s[(s.k.eq(10))&(s.method_id.eq('M6'))&(s.metric.eq('auc'))].set_index('dataset')
stb=k10.pivot(index='dataset',columns='method_id',values='mean_kuncheva')
names={'bank_loan':'Bank Loan','breast_cancer':'Breast Cancer','cervical':'Cervical Cancer','cervical_cancer':'Cervical Cancer','heart_disease':'Heart Disease','lung_cancer':'Lung Cancer','online_shoppers':'Online Shoppers','spambase':'Spambase','telco_churn':'Telco Churn','tuandromd':'TUANDROMD','uci_credit':'UCI Credit Card','uci_credit_card':'UCI Credit Card'}
def nm(s):return names.get(s,s.replace('_',' ').title())
def table(name,caption,header,rows,cols):
    txt=r'\begin{table}[htbp]\centering\small'+'\n'+r'\caption{'+caption+r'}\label{tab:'+name+'}\n'+r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+cols+r'@{}}\toprule'+'\n'+header+r'\\\midrule'+'\n'+ '\n'.join(' & '.join(map(str,r))+r'\\' for r in rows)+'\n'+r'\bottomrule\end{tabular*}\end{table}'+'\n'
    (tables/(name+'.tex')).write_text(txt)
rows=[]
for d in stb.index:
    rows.append([nm(d)]+[f'{stb.loc[d,m]:.3f}' for m in ['M2','M3','M6']]+[f'{p10.loc[d,p]:.3f}' for p in ['alpha','beta']])
table('stability_entropy','Mean pairwise Kuncheva stability and normalized selection entropy at $K=10$. Entropies use the eight nominal choices; Gamma is fixed.','Dataset & Entropy & Gini & PF & $H_\\alpha$ & $H_\\beta$',rows,'lrrrrr')
rows=[]
for d,r in ds.iterrows():
    rows.append([nm(d),int(r.p),f'{100*r.feature_reduction:.1f}',f'{100*r.retention_ratio:.2f}',f'{100*r.delta_vs_all:+.2f}',f'{pf.loc[d,"imbalance_ratio"]:.2f}'])
table('reduction_imbalance','PF at $K=10$: feature reduction, AUC retention relative to all features, absolute AUC difference in percentage points (pp), and raw imbalance ratio. Retention does not establish equivalence.','Dataset & $d$ & FRR (\\%) & Retention (\\%) & $\\Delta$ (pp) & IR',rows,'lrrrrr')
summary={'n_folds':len(f),'mean_ki':k10.groupby('method_id').mean_kuncheva.mean().to_dict(),'mean_norm_entropy':ps[(ps.k.eq(10))&(ps.parameter.ne('gamma'))].groupby('parameter').normalized_entropy.mean().to_dict(),'frr_min':float(ds.feature_reduction.min()),'frr_max':float(ds.feature_reduction.max()),'training_runs':0}
(out/'decision_extensions_summary.json').write_text(json.dumps(summary,indent=2));print(summary)
