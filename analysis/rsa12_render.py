"""Render verified budget tables for Supplement S12."""
import csv
from pathlib import Path
D=Path('analysis/data'); S=Path('supplementary')
def read(n):
 with (D/n).open() as f:return list(csv.DictReader(f))
def tab(name,header,cols,rows):
 s=[r'\begin{center}\small',r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+cols+r'@{}}\toprule',header+r'\\\midrule']
 s+=[' & '.join(map(str,r))+r'\\' for r in rows]
 s+=[r'\bottomrule\end{tabular*}\end{center}']
 (S/(name+'.tex')).write_text('\n'.join(s)+'\n')
v=read('rsa12_matched_budget.csv')
tab('S12_matched_auc',r'$K$ & Datasets & Method & AUC$_K$ & AUC$_{10}$ & $\Delta$ (pp) & W/T/L','rrlrrrr',[[r['k'],r['n_datasets'],r['method_id'],f"{float(r['mean_k']):.4f}",f"{float(r['mean_k10_same_datasets']):.4f}",f"{100*float(r['mean_delta']):+.2f}",'/'.join(r[x] for x in ['wins','ties','losses'])] for r in v if r['metric']=='auc'])
labels=dict(zip('bank_loan breast_cancer cervical heart_disease lung_cancer online_shoppers spambase telco_churn tuandromd uci_credit'.split(),['Bank Loan','Breast Cancer','Cervical Cancer','Heart Disease','Lung Cancer','Online Shoppers','Spambase','Telco Churn','TUANDROMD','UCI Credit Card']))
b=read('budget_reduction_retention_pareto.csv');pf={(r['dataset'],int(r['k'])):r for r in b if r['metric']=='auc' and r['method_id']=='M6'}
front={r['dataset']:r['pareto_all_methods'] for r in read('rsa12_all_method_pareto.csv') if r['metric']=='auc' and r['method_id']=='M6' and r['k']=='10'}
rows=[]
for d in labels:
 x=pf[d,10];rows.append([labels[d],x['p'],f"{float(x['baseline_mean']):.3f}"]+[f"{float(pf[d,k]['mean']):.3f}" if (d,k) in pf else '--' for k in [5,10,15,20,30]]+['Y' if x['pareto_within_method']=='True' else 'N','Y' if front[d]=='True' else 'N'])
tab('S12_pf_auc',r'Dataset & $d$ & M1 & 5 & 10 & 15 & 20 & 30 & PF & All','lrrrrrrrrr',rows)
