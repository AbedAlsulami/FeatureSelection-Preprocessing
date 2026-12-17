from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1];data=root/'analysis'/'data';out=root/'tables'
names={'bank_loan':'Bank Loan','breast_cancer':'Breast Cancer','cervical':'Cervical Cancer','heart_disease':'Heart Disease','lung_cancer':'Lung Cancer','online_shoppers':'Online Shoppers','spambase':'Spambase','telco_churn':'Telco Churn','tuandromd':'TUANDROMD','uci_credit':'UCI Credit Card'}
methods=['M1','M2','M3','M6'];metrics={'accuracy':'Accuracy','sensitivity':'Sensitivity','specificity':'Specificity','f1':'F1 score','auc':'ROC AUC','balanced_accuracy':'Balanced accuracy'}
def table(fname,cap,lab,header,rows,cols=None):
 cols=cols or ('l'+'r'*(len(header)-1))
 s=[r'\begin{table}[htbp]\centering\small',r'\caption{'+cap+'}'+r'\label{'+lab+'}',r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+cols+r'@{}}\toprule',' & '.join(header)+r'\\\midrule']
 s+=[' & '.join(map(str,r))+r'\\' for r in rows];s += [r'\bottomrule',r'\end{tabular*}',r'\end{table}']
 (out/(fname+'.tex')).write_text('\n'.join(s)+'\n')
x=pd.read_csv(data/'dataset_risk_audit.csv').set_index('dataset').loc[list(names)]
table('dataset_inventory','Revised dataset inventory; eligible predictors after declared exclusions and configured target counts.','tab:datasets',['Dataset','Rows','Predictors','Positive','Negative'],[[names[d],int(r.n),int(r.p),int(r.positive_count),int(r.negative_count)] for d,r in x.iterrows()])
m=pd.read_csv(data/'dataset_means.csv')
table('mainmeans','Unweighted means across ten datasets (percent). M1 uses all eligible features; M2/M3/M6 use ten.','tab:mainmeans',['Metric']+methods,[[label]+[f'{100*m[m.method_id==j][met].mean():.2f}' for j in methods] for met,label in metrics.items()])
for met,suffix,cap in [('accuracy','accuracy_by_dataset','Accuracy'),('auc','auc_by_dataset','ROC AUC')]:
 w=m.pivot(index='dataset',columns='method_id',values=met).loc[list(names)]
 table(suffix,cap+' by dataset (percent); equal-weight outer-fold means.','tab:'+suffix,['Dataset']+methods,[[names[d]]+[f'{100*r[j]:.2f}' for j in methods] for d,r in w.iterrows()])
r=pd.read_csv(data/'average_ranks.csv').pivot(index='metric',columns='method_id',values='mean_rank')
table('ranks','Average ranks across ten datasets, lower is better; midranks for ties.','tab:ranks',['Metric']+methods,[[label]+[f'{r.loc[met,j]:.2f}' for j in methods] for met,label in metrics.items()])
o=pd.read_csv(data/'friedman_omnibus.csv').set_index('metric')
table('omnibus','Friedman omnibus comparisons; permutation p-values (50,000 draws) and Holm adjustment over six metrics.','tab:omnibus',['Metric',r'$\chi^2$','Permutation $p$','Holm $p$'],[[label,f'{o.loc[met,"friedman_chi2"]:.4f}',f'{o.loc[met,"p_mc_permutation"]:.4f}',f'{o.loc[met,"p_holm_6"]:.4f}'] for met,label in metrics.items()])
t=pd.read_csv(data/'main_runtime.csv').groupby('method_id').total_seconds.sum()/3600
table('runtime','Sum of archived fold elapsed times for the main comparison; not controlled wall-clock benchmarks.','tab:runtime',['Method','Recorded hours'],[[j,f'{t[j]:.2f}'] for j in methods])
table('duplicate_risk','Duplicate-profile diagnostic from local replay, not historical membership. Overlap is the fraction of repeated test instances with a matching training profile.','tab:duplicate_risk',['Dataset','Repeated rows','Grouped','Overlap (\\%)'],[[names[d],int(r.exact_cleaned_duplicate_rows),'Yes' if r.group_duplicates_config else 'No',f'{100*r.replay_overlapping_test_row_instances/(100*r.n):.2f}'] for d,r in x.iterrows()])
def sup(fname,header,rows,cols):
 s=[r'\begin{center}\small',r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+cols+r'@{}}\toprule',' & '.join(header)+r'\\\midrule']+[' & '.join(map(str,row))+r'\\' for row in rows]+[r'\bottomrule\end{tabular*}\end{center}']
 (root/'supplementary'/(fname+'.tex')).write_text('\n'.join(s)+'\n')
c=pd.read_csv(data/'dataset_level_contrasts.csv')
sup('S2_contrasts',['Metric','Reference','PF--ref. (pp)','Wins/Ties/Losses','Holm $p$'],[[metrics[r.metric],r.comparator,f'{100*r.mean_diff:+.3f}',f'{r.wins}/{r.ties}/{r.losses}',f'{r.p_holm_18:.4f}'] for r in c.itertuples()],'llrrr')
s=pd.read_csv(data/'feature_frequencies.csv');s=s[(s.dataset=='telco_churn') & (s.k==10)].pivot(index='feature',columns='method_id',values='frequency').sort_values('M6',ascending=False)
sup('S3_telco',['Feature','Entropy (\\%)','Gini (\\%)','PF (\\%)'],[[d.replace('_',r'\_'),*[f'{100*r[j]:.1f}' for j in ['M2','M3','M6']]] for d,r in s.iterrows()],'lrrr')
