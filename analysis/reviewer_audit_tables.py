"""Regenerate RSA08 supplementary tables from archived derived data. No model fits."""
from pathlib import Path
import csv
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'analysis/data'; S=ROOT/'supplementary'
def read(name):
    with (D/name).open() as f: return list(csv.DictReader(f))
def esc(s):
    trans={'_':r'\_', '&':r'\&', '%':r'\%', '#':r'\#', '$':r'\$', '{':r'\{','}':r'\}', '~':r'\textasciitilde{}','^':r'\textasciicircum{}','\\':r'\textbackslash{}'}
    return ''.join(trans.get(c,c) for c in s)
labs=dict(zip('bank_loan breast_cancer cervical heart_disease lung_cancer online_shoppers spambase telco_churn tuandromd uci_credit'.split(), ['Bank Loan','Breast Cancer','Cervical Cancer','Heart Disease','Lung Cancer','Online Shoppers','Spambase','Telco Churn','TUANDROMD','UCI Credit Card']))
metrics={'accuracy':'Accuracy','sensitivity':'Sensitivity','specificity':'Specificity','f1':'F1','auc':'ROC AUC','balanced_accuracy':'Balanced accuracy'}
r=read('dataset_level_contrasts.csv'); assert len(r)==18
lines=[r'\begin{center}\small',r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrr@{}}\toprule',r'Metric & Ref. & Nominal 95\% CI (pp) & Raw $p$ & $r_{rb}$\\\midrule']
for x in r:
    lo,hi=(100*float(x[k]) for k in ('ci95_t_low_exploratory','ci95_t_high_exploratory'))
    lines.append(f"{metrics[x['metric']]} & {x['comparator']} & [{lo:+.3f}, {hi:+.3f}] & {float(x['signed_rank_p_exact']):.4f} & {float(x['rank_biserial']):+.3f}"+r'\\')
lines += [r'\bottomrule\end{tabular*}\end{center}']
(S/'S2_intervals.tex').write_text('\n'.join(lines)+'\n')
groups=defaultdict(list)
for x in read('feature_frequencies.csv'):
    if x['k']=='10': groups[(x['dataset'], x['method_id'])].append(x)
assert len(groups)==30
out=[]
for (d,m), rows in sorted(groups.items()):
    assert sum(int(x['count']) for x in rows)==10000
    for i,x in enumerate(sorted(rows,key=lambda x:(-int(x['count']),x['feature']))[:10],1): out.append(dict(dataset=d,method_id=m,frequency_rank=i,feature=x['feature'],count=x['count'],frequency=x['frequency']))
with (D/'rsa08_top10_frequency_summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader();w.writerows(out)
assert len(out)==300
lines=[r'\begin{center}\footnotesize',r'\begin{tabularx}{\linewidth}{@{}l*{3}{>{\raggedright\arraybackslash}X}@{}}\toprule',r'Dataset & M2 & M3 & M6\\\midrule']
for d,label in labs.items():
    cells=[]
    for m in ('M2','M3','M6'):
        a=[x for x in out if x['dataset']==d and x['method_id']==m][:3]
        cells.append(r'\newline '.join(esc(x['feature']).replace(r'\_',r'\_\allowbreak{}').replace('/',r'/\allowbreak{}').replace('->',r'->\allowbreak{}')+f" ({100*float(x['frequency']):.1f}\\%)" for x in a))
    lines.append(' & '.join([label]+cells)+r'\\')
lines += [r'\bottomrule\end{tabularx}\end{center}']
(S/'S7_feature_examples.tex').write_text('\n'.join(lines)+'\n')
risk=read('dataset_risk_audit.csv'); assert len(risk)==10
lines=[r'\begin{center}\small',r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrr@{}}\toprule',r'Dataset & Positive label & Missing cells & Profile groups & Mixed labels\\\midrule']
for x in risk:
    lines.append(' & '.join([labs[x['dataset']],esc(x['positive_label']),x['missing_cells'],x['duplicate_groups'],x['conflicting_label_groups']])+r'\\')
lines += [r'\bottomrule\end{tabular*}\end{center}']
(S/'S8_data_diagnostics.tex').write_text('\n'.join(lines)+'\n')
print('18 interval rows, 300 feature-frequency rows, 10 dataset diagnostics verified.')
