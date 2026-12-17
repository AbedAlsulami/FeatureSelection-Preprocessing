"""Render the new statistical supplement and original AUC figure from audited values."""
from pathlib import Path
import csv,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parents[1];D=root/'analysis/data';S=root/'supplementary'
def read(n):
 with (D/n).open() as f:return list(csv.DictReader(f))
names={'accuracy':'Accuracy','sensitivity':'Sensitivity','specificity':'Specificity','f1':'F1 score','auc':'ROC AUC','balanced_accuracy':'Balanced accuracy'}
rows=read('rsa09_exact_friedman.csv')
s=[r'\begin{center}\small',r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}\toprule',r'Metric & Monte Carlo $p$ & Exact $p$ & MC Holm $p$ & Exact Holm $p$\\\midrule']
for x in rows:s.append(' & '.join([names[x['metric']]]+[f'{float(x[k]):.4f}' for k in ('p_mc_archived','p_exact','p_holm_mc_archived','p_holm_exact_6')])+r'\\')
s += [r'\bottomrule\end{tabular*}\end{center}']
(S/'S9_exact_friedman.tex').write_text('\n'.join(s)+'\n')
z={x['comparator']:x for x in read('rsa09_cross_recomputed.csv') if x['metric']=='auc'}
x,lo,hi=(np.array([float(z[m][k])*100 for m in ['M1','M2','M3']]) for k in ['mean_diff','ci95_t_low_exploratory','ci95_t_high_exploratory'])
fig,ax=plt.subplots(figsize=(6.5,3.0));ax.errorbar(x,[2,1,0],xerr=[x-lo,hi-x],fmt='o',color='#21618c',capsize=4);ax.axvline(0,ls='--',color='gray');ax.set_yticks([2,1,0],['PF - All features','PF - Entropy','PF - Gini']);ax.set_xlabel('Mean paired AUC difference (percentage points)');ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(root/'figures/F06_auc_contrasts.pdf');plt.close(fig)
