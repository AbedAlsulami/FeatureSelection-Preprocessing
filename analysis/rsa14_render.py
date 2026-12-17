"""Render S14 timing and tradeoff tables from the archived workbook audit."""
from pathlib import Path
import csv
D=Path('analysis/data');S=Path('supplementary')
def read(n):
 with (D/n).open() as f:return list(csv.DictReader(f))
def tab(name,header,cols,rows):
 s=[r'\begin{center}\small',r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+cols+r'@{}}\toprule',header+r'\\\midrule']
 s+=[' & '.join(map(str,r))+r'\\' for r in rows];s+=[r'\bottomrule\end{tabular*}\end{center}']
 (S/(name+'.tex')).write_text('\n'.join(s)+'\n')
labels=dict(zip('bank_loan breast_cancer cervical heart_disease lung_cancer online_shoppers spambase telco_churn tuandromd uci_credit'.split(),['Bank Loan','Breast Cancer','Cervical Cancer','Heart Disease','Lung Cancer','Online Shoppers','Spambase','Telco Churn','TUANDROMD','UCI Credit Card']))
v={(r['dataset'],r['method_id']):r for r in read('rsa14_runtime_details.csv')}
c={(r['dataset'],r['comparator']):r for r in read('rsa14_runtime_contrasts.csv')}
tab('S14_time_dataset',r'Dataset & M1 & M2 & M3 & M6 & PF/M2 & PF/M3','lrrrrrr',[[labels[d]]+[f"{float(v[d,m]['mean_seconds']):.3f}" for m in ['M1','M2','M3','M6']]+[f"{float(c[d,m]['ratio_of_means']):.2f}" for m in ['M2','M3']] for d in labels])
tab('S14_time_auc',r'Method & Hours & Mean s/fold & Mean AUC & PF $\Delta$ AUC (pp)','lrrrr',[[r['method_id'],f"{float(r['total_hours']):.2f}",f"{float(r['mean_seconds']):.3f}",f"{float(r['mean_auc']):.5f}",f"{100*(float(read('rsa14_runtime_totals.csv')[-1]['mean_auc'])-float(r['mean_auc'])):+.3f}"] for r in read('rsa14_runtime_totals.csv')])
