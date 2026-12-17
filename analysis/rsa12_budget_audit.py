"""Independent archived fixed-budget analysis. No model fits or new K selection."""
import argparse,csv,gzip,math,statistics as st,hashlib,json
from pathlib import Path
from collections import defaultdict,Counter
from itertools import product
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('analysis/data'));a=p.parse_args();D=a.out
def read(n):
 with (D/n).open() as f:return list(csv.DictReader(f))
def write(n,rows):
 with (D/n).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
mets=['accuracy','sensitivity','specificity','f1','auc','balanced_accuracy']; ms=['M2','M3','M6']; ks=[5,10,15,20,30]
dims=Counter(r['dataset'] for r in read('predictor_inventory.csv') if r['role']=='eligible')
g=defaultdict(dict);keys=set(product(range(100),range(10)))
with gzip.open(a.input,'rt') as f:
 for r in csv.DictReader(f):
  d,m=r['dataset'],r['method_id'];k=int(r['n_selected']);assert k<=dims[d] and (m=='M1' and k==dims[d] or m in ms and k==int(float(r['k'])) and k in ks)
  key=int(r['repeat']),int(r['outer_fold']);q=g[d,k,m];assert key not in q
  v=tuple(float(r[t]) for t in mets);assert all(0<=x<=1 for x in v) and math.isclose(v[-1],(v[1]+v[2])/2,abs_tol=1e-14)
  q[key]=(v,(int(r['n_train']),int(r['n_test'])))
assert len(g)==109 and all(set(q)==keys for q in g.values())
mean={key:tuple(st.mean(x[0][j] for x in q.values()) for j in range(len(mets))) for key,q in g.items()}
checks=[];rows=[];availability=[];matched=[];detail=[];pareto=[];pairs=0;size_mismatch=0
def eq(x,y):return math.isclose(x,y,abs_tol=2e-12,rel_tol=1e-10)
def check(key,field,old,new):
 ok=(old==str(new)) if isinstance(new,bool) else (old=='' if new is None else eq(float(old),new))
 checks.append(dict(key='|'.join(map(str,key)),field=field,stored=old,recomputed=new,match=ok))
ref={(r['dataset'],int(r['k']),r['method_id'],r['metric']):r for r in read('budget_reduction_retention_pareto.csv')}
ref2={(r['dataset'],int(r['k']),r['method_id'],r['metric']):r for r in read('k_sensitivity.csv')}
for d,dim in sorted(dims.items()):
 for k in ks:
  exists=[(d,k,m) in g for m in ms];assert len(set(exists))==1
  availability.append(dict(dataset=d,p=dim,k=k,feasible=k<=dim,archived=exists[0],status='archived' if exists[0] else 'feasible_not_archived' if k<=dim else 'infeasible'))
 for m in ms:
  for k in ks:
   if (d,k,m) not in g:continue
   for j,met in enumerate(mets):
    v=mean[d,k,m][j];b=mean[d,dim,'M1'][j];front=not any(kk<k and mean[d,kk,m][j]>=v for kk in ks if (d,kk,m) in mean)
    # Exact tradeoff based on archived mean, no rounded ties.
    row=dict(dataset=d,k=k,method_id=m,metric=met,mean=v,p=dim,feature_reduction=1-k/dim,baseline_mean=b,delta_vs_all=v-b,retention_ratio=v/b if b>0 else None,pareto_within_method=front)
    key=d,k,m,met;rows.append(row)
    for field in ('mean','p','feature_reduction','baseline_mean','delta_vs_all','retention_ratio','pareto_within_method'):check(key,field,ref[key][field],row[field])
    check(key,'k_sensitivity.mean',ref2[key]['mean'],v)
   if k==10:continue
   q=g[d,k,m];r=g[d,10,m];pairs+=len(keys);size_mismatch+=sum(q[x][1]!=r[x][1] for x in keys)
   for j,met in enumerate(mets):
    delta=mean[d,k,m][j]-mean[d,10,m][j]
    detail.append(dict(dataset=d,k=k,method_id=m,metric=met,mean_k=mean[d,k,m][j],mean_k10=mean[d,10,m][j],delta_vs_k10=delta))
 # Cross-method and all-feature Pareto frontier per dataset and metric.
 cand=[(k,m) for D0,k,m in g if D0==d]
 for j,met in enumerate(mets):
  for k,m in cand:
   v=mean[d,k,m][j]
   front=not any(kk<=k and mean[d,kk,mm][j]>=v and (kk<k or mean[d,kk,mm][j]>v) for kk,mm in cand)
   pareto.append(dict(dataset=d,k=k,method_id=m,metric=met,mean=v,pareto_all_methods=front))
assert len(rows)==len(ref)==len(ref2)==594
for k in [5,15,20,30]:
 for m in ms:
  for met in mets:
   x=[r for r in detail if r['k']==k and r['method_id']==m and r['metric']==met];v=[r['delta_vs_k10'] for r in x]
   matched.append(dict(k=k,method_id=m,metric=met,n_datasets=len(x),mean_k=st.mean(r['mean_k'] for r in x),mean_k10_same_datasets=st.mean(r['mean_k10'] for r in x),mean_delta=st.mean(v),wins=sum(t>1e-12 for t in v),ties=sum(abs(t)<=1e-12 for t in v),losses=sum(t< -1e-12 for t in v),datasets=';'.join(r['dataset'] for r in x)))
for n,x in [('rsa12_field_checks.csv',checks),('rsa12_availability.csv',availability),('rsa12_matched_budget.csv',matched),('rsa12_dataset_budget_deltas.csv',detail),('rsa12_all_method_pareto.csv',pareto)]:write(n,x)
pf=[r for r in rows if r['method_id']=='M6' and r['metric']=='auc']
summary=dict(input_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),records=sum(map(len,g.values())),configurations=len(g),field_checks=len(checks),field_mismatches=sum(not r['match'] for r in checks),matched_record_pairs=pairs,mismatched_sizes=size_mismatch,feasible_missing=sum(r['status']=='feasible_not_archived' for r in availability),coverage={k:sum(r['k']==k and r['archived'] for r in availability) for k in ks},pf_k10_pareto_within=sum(r['k']==10 and r['pareto_within_method'] for r in pf),pf_k10_pareto_all=sum(r['k']==10 and r['method_id']=='M6' and r['metric']=='auc' and r['pareto_all_methods'] for r in pareto),pf_k10_mean_frr=st.mean(r['feature_reduction'] for r in pf if r['k']==10),pf_k10_mean_retention=st.mean(r['retention_ratio'] for r in pf if r['k']==10),pf_k10_auc_ge_all=sum(r['k']==10 and r['delta_vs_all']>=-1e-12 for r in pf),training_runs=0,historical_membership_verified=False)
(D/'rsa12_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if summary['field_mismatches']:print('MISMATCHES',*[r for r in checks if not r['match']][:20],sep='\n')
assert summary['field_mismatches']==0
