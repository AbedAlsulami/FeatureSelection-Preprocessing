"""Generate the parameter verification supplement and dataset/budget heatmap."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parents[1];D=root/'analysis/data';S=root/'supplementary'
def read(n):
 with (D/n).open() as f:return list(csv.DictReader(f))
labels=dict(zip('bank_loan breast_cancer cervical heart_disease lung_cancer online_shoppers spambase telco_churn tuandromd uci_credit'.split(),['Bank Loan','Breast Cancer','Cervical Cancer','Heart Disease','Lung Cancer','Online Shoppers','Spambase','Telco Churn','TUANDROMD','UCI Credit Card']))
d=read('rsa10_dataset_budget.csv');b=read('rsa10_budget_summary.csv')
s=[r'\begin{center}\small',r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}\toprule',r'Dataset & Pairs & Modal pair & Modal (\%) & Joint $H$ & Agreement\\\midrule']
for x in d:
 if x['k']!='10':continue
 s.append(' & '.join([labels[x['dataset']],x['distinct_pairs'],f"({float(x['modal_alpha']):g}, {float(x['modal_beta']):g})",f"{100*float(x['modal_fraction']):.1f}",f"{float(x['normalized_joint_entropy']):.3f}",f"{float(x['all_pair_agreement']):.3f}"])+r'\\')
s+=[r'\bottomrule\end{tabular*}\end{center}'];(S/'S10_dataset_parameters.tex').write_text('\n'.join(s)+'\n')
s=[r'\begin{center}\small',r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}rrrrrr@{}}\toprule',r'$K$ & Datasets & Records & Pairs & Lower pair (\%) & Pooled $H$\\\midrule']
for x in b:s.append(' & '.join([x['k'],x['n_datasets'],x['n_records'],x['observed_pairs'],f"{100*float(x['lower_pair_fraction']):.2f}",f"{float(x['pooled_normalized_joint_entropy']):.3f}"])+r'\\')
s+=[r'\bottomrule\end{tabular*}\end{center}'];(S/'S10_budget_parameters.tex').write_text('\n'.join(s)+'\n')
k=[5,10,15,20,30];lookup={(x['dataset'],int(x['k'])):100*float(x['lower_pair_fraction']) for x in d}
v=np.array([[lookup.get((name,budget),np.nan) for budget in k] for name in labels]);assert np.isfinite(v).sum()==33
fig,ax=plt.subplots(figsize=(6.8,4.9));cmap=plt.get_cmap('Blues').copy();cmap.set_bad('#efefef');im=ax.imshow(np.ma.masked_invalid(v),vmin=0,vmax=100,aspect='auto',cmap=cmap)
ax.set_xticks(range(len(k)),k);ax.set_yticks(range(len(labels)),list(labels.values()));ax.set_xlabel('Feature budget K')
for i in range(len(labels)):
 for j in range(len(k)):
  val=v[i,j];ax.text(j,i,'--' if not np.isfinite(val) else f'{val:.1f}',ha='center',va='center',fontsize=9,color='white' if val>65 else '#303030')
fig.colorbar(im,ax=ax,label='Lower-pair frequency (%)');fig.tight_layout();fig.savefig(root/'figures/F07_lower_pair_by_dataset_budget.pdf');plt.close(fig)
