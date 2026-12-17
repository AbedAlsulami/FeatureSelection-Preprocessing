"""Render S13 tables; no model training."""
import csv,statistics as st
from pathlib import Path
D=Path('analysis/data');S=Path('supplementary')
with (D/'rsa13_class_performance.csv').open() as f:r=list(csv.DictReader(f))
labels=dict(zip('bank_loan breast_cancer cervical heart_disease lung_cancer online_shoppers spambase telco_churn tuandromd uci_credit'.split(),['Bank Loan','Breast Cancer','Cervical Cancer','Heart Disease','Lung Cancer','Online Shoppers','Spambase','Telco Churn','TUANDROMD','UCI Credit Card']))
def tab(name,header,cols,rows):
 s=[r'\begin{center}\small',r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+cols+r'@{}}\toprule',header+r'\\\midrule']
 s+=[' & '.join(map(str,r))+r'\\' for r in rows]
 s+=[r'\bottomrule\end{tabular*}\end{center}']
 (S/(name+'.tex')).write_text('\n'.join(s)+'\n')
def fmt(x):return f'{float(x):.3f}'
tab('S13_pf_class',r'Dataset & Minority & Fraction & Recall$_{min}$ & Recall$_{maj}$ & BA & Zero','llrrrrr',[[labels[x['dataset']],x['minority_label'],fmt(x['minority_fraction']),fmt(x['minority_recall']),fmt(x['majority_recall']),fmt(x['balanced_accuracy']),x['zero_minority_recall_folds']] for x in r if x['method_id']=='M6'])
rows=[]
for m in ['M1','M2','M3','M6']:
 x=[y for y in r if y['method_id']==m]
 rows.append([m]+[f"{st.mean(float(y[t]) for y in x):.4f}" for t in ['minority_recall','majority_recall','balanced_accuracy']]+[str(sum(int(y[t]) for y in x)) for t in ['zero_minority_recall_folds','constant_positive_unique_folds','constant_negative_unique_folds']])
tab('S13_method_class',r'Method & Recall$_{min}$ & Recall$_{maj}$ & BA & Zero & Const. pos. & Const. neg.','lrrrrrr',rows)
