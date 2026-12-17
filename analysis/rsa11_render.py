"""Generate RSA11 supplement tables from independently audited feature stability."""
from pathlib import Path
import csv
root=Path(__file__).resolve().parents[1];D=root/'analysis/data';S=root/'supplementary'
def read(n):
 with (D/n).open() as f:return list(csv.DictReader(f))
labels=dict(zip('bank_loan breast_cancer cervical heart_disease lung_cancer online_shoppers spambase telco_churn tuandromd uci_credit'.split(),['Bank Loan','Breast Cancer','Cervical Cancer','Heart Disease','Lung Cancer','Online Shoppers','Spambase','Telco Churn','TUANDROMD','UCI Credit Card']))
d=read('rsa11_stability_details.csv');b=read('rsa11_budget_summary.csv')
s=[r'\begin{center}\small',r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}\toprule',r'Dataset & Always & $\geq90\%$ & Distinct sets & Exact set agr. & Kuncheva\\\midrule']
for x in d:
 if x['k']!='10' or x['method_id']!='M6':continue
 s.append(' & '.join([labels[x['dataset']],x['always_selected_features'],x['selected_at_least_90pct'],x['distinct_subsets'],f"{float(x['exact_subset_agreement']):.3f}",f"{float(x['mean_kuncheva']):.3f}"])+r'\\')
s+=[r'\bottomrule\end{tabular*}\end{center}'];(S/'S11_pf_core.tex').write_text('\n'.join(s)+'\n')
s=[r'\begin{center}\small',r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}rrrrrrrr@{}}\toprule',r' & & \multicolumn{3}{c}{Jaccard} & \multicolumn{3}{c}{Kuncheva}\\',r'$K$ & Datasets & M2 & M3 & M6 & M2 & M3 & M6\\\midrule']
for k in sorted({int(x['k']) for x in b}):
 x=[next(y for y in b if int(y['k'])==k and y['method_id']==m) for m in ('M2','M3','M6')]
 s.append(' & '.join([str(k),x[0]['n_datasets']]+[f"{float(y[f]):.3f}" for f in ['mean_jaccard','mean_kuncheva'] for y in x])+r'\\')
s+=[r'\bottomrule\end{tabular*}\end{center}'];(S/'S11_budget_stability.tex').write_text('\n'.join(s)+'\n')
s=[r'\begin{center}\small',r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}rrrrrr@{}}\toprule',r'$K$ & Repeat & Fold & Ref. & PF AUC & Ref. AUC\\\midrule']
for x in read('rsa11_same_subset_metric_exceptions.csv'):
 s.append(' & '.join([x['k'],x['repeat'],x['outer_fold'],x['comparator'],f"{float(x['pf_auc']):.6f}",f"{float(x['comparator_auc']):.6f}"])+r'\\')
s+=[r'\bottomrule\end{tabular*}\end{center}'];(S/'S11_auc_exceptions.tex').write_text('\n'.join(s)+'\n')
