"""Independent parameter-choice audit from archived RSA02 records. No fitting."""
import argparse,csv,gzip,hashlib,json,math,statistics
from pathlib import Path
from collections import Counter,defaultdict
from decimal import Decimal
from itertools import product
from scipy.stats import spearmanr
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--reference',type=Path,default=Path(__file__).resolve().parent/'data');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
A=list(map(Decimal,('0.01','0.1','0.25','0.5','0.75','0.9','0.95','1')))
B=list(map(Decimal,('0.01','0.1','0.2','0.25','0.3','0.35','0.45','0.5')))
G=Decimal('0.01');keys=set(product(range(100),range(10)))
def read(name):
 with (a.reference/name).open() as f:return list(csv.DictReader(f))
def write(name,rows):
 with (a.out/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ent(c): 
 n=sum(c.values());return -math.fsum((v/n)*math.log2(v/n) for v in c.values())
def pairs(c):return sum(v*(v-1)//2 for v in c.values())
def mode(c):return min(c,key=lambda v:(-c[v],v))
def tofloat(x):return float(x)
f=defaultdict(dict);n=0
with gzip.open(a.input,'rt',newline='') as src:
 for r in csv.DictReader(src):
  if r['method_id']!='M6':continue
  d,k=r['dataset'],int(float(r['k']));key=(int(r['repeat']),int(r['outer_fold']))
  pair=tuple(Decimal(r[x]) for x in ('alpha','beta','gamma'))
  assert pair[0] in A and pair[1] in B and pair[2]==G
  assert key not in f[d,k];assert (k==10)==(r['scope']=='main')
  f[d,k][key]=pair;n+=1
assert n==33000 and len(f)==33 and all(set(v)==keys for v in f.values())
marg=[];joint=[];summ=[];bound=[];details=[];budget=[];cross=[];reps=[]
for (d,k),g in sorted(f.items()):
 c=Counter(g.values());N=len(g);md=mode(c);lo=(A[0],B[0],G)
 for x,count in sorted(c.items()):joint.append(dict(dataset=d,k=k,alpha=float(x[0]),beta=float(x[1]),gamma=float(x[2]),count=count,frequency=count/N))
 for i,par,grid in [(0,'alpha',A),(1,'beta',B),(2,'gamma',A)]:
  m=Counter(x[i] for x in g.values());mdp=mode(m)
  for val,count in sorted(m.items()):marg.append(dict(dataset=d,k=k,parameter=par,value=float(val),count=count,frequency=count/N))
  e=ent(m)
  summ.append(dict(dataset=d,k=k,parameter=par,unique_values=len(m),mode=float(mdp),mode_fraction=m[mdp]/N,entropy_bits=e,minimum=float(min(m)),maximum=float(max(m))))
  bound.append(dict(dataset=d,k=k,parameter=par,normalized_entropy=e/3 if i<2 else None,stability_index=1-e/3 if i<2 else None,lower_fraction=m[grid[0]]/N,upper_fraction=m[grid[-1]]/N))
 within=0;repeat_h=[];repeat_lower=[];repeat_mode=[]
 for repeat in range(100):
  r=Counter(g[repeat,j] for j in range(10));within+=pairs(r);repeat_h.append(ent(r)/6);repeat_lower.append(r[lo]/10);repeat_mode.append(max(r.values())/10)
  reps.append(dict(dataset=d,k=k,repeat=repeat,distinct_pairs=len(r),lower_pair_fraction=r[lo]/10,modal_pair_fraction=max(r.values())/10,normalized_joint_entropy=ent(r)/6))
 within_total=100*math.comb(10,2);all_total=math.comb(N,2);same=pairs(c)
 details.append(dict(dataset=d,k=k,n_records=N,distinct_pairs=len(c),modal_alpha=float(md[0]),modal_beta=float(md[1]),modal_fraction=c[md]/N,lower_pair_fraction=c[lo]/N,normalized_joint_entropy=ent(c)/6,all_pair_agreement=same/all_total,within_repeat_pair_agreement=within/within_total,between_repeat_pair_agreement=(same-within)/(all_total-within_total),mean_within_repeat_entropy=statistics.mean(repeat_h),mean_repeat_modal_fraction=statistics.mean(repeat_mode),repeats_all_same_pair=sum(x==1 for x in repeat_mode)))
 if k!=10:
  g10=f[d,10];cross.append(dict(dataset=d,k=k,reference_k=10,matching_record_keys=N,pair_agreement=sum(g[x]==g10[x] for x in keys)/N,alpha_agreement=sum(g[x][0]==g10[x][0] for x in keys)/N,beta_agreement=sum(g[x][1]==g10[x][1] for x in keys)/N))
for k in sorted({k for d,k in f}):
 rows=[x for (d,K),g in f.items() if K==k for x in g.values()];c=Counter(rows);N=len(rows);md=mode(c)
 budget.append(dict(k=k,n_datasets=N//1000,n_records=N,observed_pairs=len(c),lower_alpha_fraction=sum(v for x,v in c.items() if x[0]==A[0])/N,lower_beta_fraction=sum(v for x,v in c.items() if x[1]==B[0])/N,lower_pair_fraction=c[A[0],B[0],G]/N,modal_alpha=float(md[0]),modal_beta=float(md[1]),modal_fraction=c[md]/N,pooled_normalized_joint_entropy=ent(c)/6))
checks=[]
def verify(rows,filename,keys):
 def key(r):
  return tuple(str(Decimal(str(r[k])).normalize()) if k in ('k','alpha','beta','gamma','value') else str(r[k]) for k in keys)
 old={key(x):x for x in read(filename)};assert len(old)==len(rows),(filename,len(old),len(rows))
 for r in rows:
  o=old[key(r)]
  for k,v in r.items():
   if k in keys:continue
   ok=o[k]=='' if v is None else math.isclose(float(v),float(o[k]),abs_tol=2e-12,rel_tol=1e-10)
   checks.append(dict(table=filename,key='|'.join(key(r)),field=k,reference=o[k],recomputed=v,match=ok))
verify(marg,'parameter_marginals.csv',['dataset','k','parameter','value'])
verify(joint,'parameter_joint_distribution.csv',['dataset','k','alpha','beta','gamma'])
verify(summ,'parameter_summary.csv',['dataset','k','parameter'])
verify(bound,'parameter_entropy_boundary.csv',['dataset','k','parameter'])
ds={x['dataset']:x for x in read('dataset_risk_audit.csv')};p10=[x for x in details if x['k']==10]
assoc=[]
for target in ['normalized_joint_entropy','lower_pair_fraction']:
 for var in ['n','p','minority_fraction']:
  v=[float(ds[x['dataset']][var]) if var!='minority_fraction' else min(float(ds[x['dataset']]['positive_count']),float(ds[x['dataset']]['negative_count']))/float(ds[x['dataset']]['n']) for x in p10]
  rho=float(spearmanr(v,[x[target] for x in p10]).statistic);assoc.append(dict(outcome=target,variable=var,n_datasets=10,spearman_rho=rho))
for name,rows in [('rsa10_field_checks.csv',checks),('rsa10_dataset_budget.csv',details),('rsa10_budget_summary.csv',budget),('rsa10_repeat_summary.csv',reps),('rsa10_matched_budget_agreement.csv',cross),('rsa10_dataset_associations.csv',assoc)]:write(name,rows)
sumry=dict(input_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),records=n,configurations=len(f),primary_records=10000,valid_grid_records=n,gamma_fixed_records=n,field_checks=len(checks),field_mismatches=sum(not x['match'] for x in checks),primary_lower_pair_fraction=next(x['lower_pair_fraction'] for x in budget if x['k']==10),primary_distinct_pairs=next(x['observed_pairs'] for x in budget if x['k']==10),mean_primary_joint_entropy=statistics.mean(x['normalized_joint_entropy'] for x in p10),mean_primary_pair_agreement=statistics.mean(x['all_pair_agreement'] for x in p10),mean_primary_within_repeat_pair_agreement=statistics.mean(x['within_repeat_pair_agreement'] for x in p10),mean_primary_between_repeat_pair_agreement=statistics.mean(x['between_repeat_pair_agreement'] for x in p10),matched_budget_records=sum(x['matching_record_keys'] for x in cross),training_runs=0,historical_membership_verified=False,inner_search_verified=False)
(a.out/'rsa10_summary.json').write_text(json.dumps(sumry,indent=2));print(json.dumps(sumry,indent=2))
assert sumry['field_mismatches']==0
