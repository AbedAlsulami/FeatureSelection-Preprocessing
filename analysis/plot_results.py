import argparse
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.dpi':300})
palette={'M1':'#4D4D4D','M2':'#2474A8','M3':'#D17C32','M6':'#168B75'}
labels={'bank_loan':'Bank Loan','breast_cancer':'Breast Cancer','cervical':'Cervical','heart_disease':'Heart Disease','lung_cancer':'Lung Cancer','online_shoppers':'Online Shoppers','spambase':'Spambase','telco_churn':'Telco Churn','tuandromd':'TUANDROMD','uci_credit':'UCI Credit Card'}
def save(fig,name):
 fig.savefig(a.out/(name+'.png'),bbox_inches='tight');fig.savefig(a.out/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
b=pd.read_csv(a.results/'between_method_overlap.csv');w=b[b.k.eq(10)].pivot(index='dataset',columns='comparator',values='mean_jaccard').loc[list(labels)]
fig,ax=plt.subplots(figsize=(8.7,5.3));x=np.arange(len(w));ax.barh(x-.17,w.M2,height=.32,label='PF vs. Entropy',color=palette['M2']);ax.barh(x+.17,w.M3,height=.32,label='PF vs. Gini',color=palette['M3']);ax.set_yticks(x,[labels[d] for d in w.index]);ax.invert_yaxis();ax.set_xlim(0,1.04);ax.set_xlabel('Mean Jaccard similarity (K=10)');ax.legend(loc='upper center',bbox_to_anchor=(.5,1.12),ncol=2,frameon=False);ax.grid(axis='x',alpha=.18)
save(fig,'F01_feature_overlap_k10')
q=pd.read_csv(a.results/'parameter_marginals.csv');fig,axes=plt.subplots(1,2,figsize=(10,4.3))
for par,ax in zip(['alpha','beta'],axes):
 v=q[(q.k==10)&(q.parameter==par)].groupby('value')['count'].sum().sort_index()
 ax.bar([str(x) for x in v.index],100*v/10000,color=palette['M6']);ax.set_title('$'+chr(92)+par+'$');ax.set_ylabel('Selection frequency (%)');ax.set_ylim(0,100);ax.tick_params(axis='x',rotation=35);ax.grid(axis='y',alpha=.18)
fig.suptitle('PF parameter selections at K=10 (10,000 outer folds)');fig.tight_layout()
save(fig,'F02_parameter_frequencies_k10')
k=pd.read_csv(a.results/'k_sensitivity.csv');fig,axes=plt.subplots(5,2,figsize=(8.5,10),sharey=True)
for ds,ax in zip(labels,axes.flat):
 for m in ['M2','M3','M6']:
  v=k[(k.dataset==ds)&(k.method_id==m)&(k.metric=='auc')].sort_values('k')
  ax.plot(v.k,v['mean'],marker='o',markersize=3,label=m,color=palette[m])
 ax.set_title(labels[ds]);ax.axvline(10,linestyle=':',color='#999999');ax.grid(alpha=.15);ax.set_xticks(sorted(k[k.dataset==ds].k.unique()));ax.set_ylim(.4,1.02)
for ax in axes[:,0]:ax.set_ylabel('Mean ROC AUC')
for ax in axes[1,:]:ax.set_xlabel('K')
h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=3,frameon=False);fig.tight_layout(rect=[0,0,1,.94]);save(fig,'F03_k_sensitivity_auc')
i=pd.read_csv(a.results/'class_imbalance.csv');v=i[i.method_id=='M6'].set_index('dataset').loc[list(labels)];fig,ax=plt.subplots(figsize=(9.2,5.1));x=np.arange(len(v));ax.barh(x-.18,v.accuracy,height=.34,color='#2474A8',label='Accuracy');ax.barh(x+.18,v.balanced_accuracy,height=.34,color='#168B75',label='Balanced accuracy');ax.scatter(v.majority_accuracy,x,color='#303030',marker='|',s=130,label='Majority-class proportion',zorder=4);ax.set_yticks(x,[labels[d] for d in v.index]);ax.invert_yaxis();ax.set_xlim(0,1.03);ax.set_xlabel('Score at K=10');ax.grid(axis='x',alpha=.18);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.16),ncol=3,frameon=False);save(fig,'F04_imbalance_diagnostics')
