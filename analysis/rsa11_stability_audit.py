"""Independent bit-mask stability audit of RSA02 consolidated records. No fits."""
from pathlib import Path
import argparse,csv,gzip,json,hashlib,math,statistics as st
from collections import Counter,defaultdict
from itertools import product,combinations
from scipy.stats import spearmanr
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--reference',type=Path,default=Path(__file__).resolve().parent/'data');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
metrics=['accuracy','sensitivity','specificity','f1','auc','balanced_accuracy'];methods=['M2','M3','M6'];keys=set(product(range(100),range(10)))
def read(n):
 with (a.reference/n).open() as f:return list(csv.DictReader(f))
def write(n,rows):
 with (a.out/n).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
U=defaultdict(list)
for r in read('predictor_inventory.csv'):
 if r['role']=='eligible':U[r['dataset']].append(r['column'])
assert len(U)==10 and all(len(v)==len(set(v)) for v in U.values())
index={d:{x:i for i,x in enumerate(v)} for d,v in U.items()}
g=defaultdict(dict);n_all=0;n_m1=0
with gzip.open(a.input,'rt',newline='') as src:
 for r in csv.DictReader(src):
  d,m=r['dataset'],r['method_id'];n_all+=1;fs=json.loads(r['selected_features'])
  assert len(fs)==len(set(fs))==int(r['n_selected']) and set(fs)<=set(U[d])
  mask=sum(1<<index[d][f] for f in fs)
  if m=='M1':
   assert mask==(1<<len(U[d]))-1;n_m1+=1;continue
  k=int(float(r['k']));key=int(r['repeat']),int(r['outer_fold']);assert len(fs)==k and key not in g[d,k,m]
  g[d,k,m][key]=(mask,tuple(fs),tuple(float(r[v]) for v in metrics))
assert n_all==109000 and n_m1==10000 and len(g)==99 and all(set(x)==keys for x in g.values())
freq=[];within=[];chance=[];extra=[];hist=[];between=[];conditional=[];extra_between=[];means=[];nested=[];discrepant=[]
def j(i,k):return i/(2*k-i)
def kun(i,k,p):return (i-k*k/p)/(k-k*k/p) if k<p else None
def overlap_hist(c):
 # Integer intersection histogram from weighted distinct masks. Self-pairs counted only for distinct records.
 h=Counter()
 for x,n in c.items():h[x.bit_count()]+=math.comb(n,2)
 for (x,n),(y,m) in combinations(c.items(),2):h[(x&y).bit_count()]+=n*m
 return h
# independent check against naive individual-record enumeration in small example.
toy=[3,3,5,6,5]
assert overlap_hist(Counter(toy))==Counter((x&y).bit_count() for x,y in combinations(toy,2))
for (d,k,m),v in sorted(g.items()):
 p=len(U[d]);N=len(v);c=Counter(x[0] for x in v.values());h=overlap_hist(c);den=math.comb(N,2)
 assert sum(h.values())==den
 counts=[sum(n for mask,n in c.items() if mask&(1<<i)) for i in range(p)];assert sum(counts)==N*k
 for x,count in zip(U[d],counts):freq.append(dict(dataset=d,k=k,method_id=m,feature=x,count=count,frequency=count/N))
 ij=math.fsum(n*j(i,k) for i,n in h.items())/den;inter=sum(i*n for i,n in h.items())/den
 assert math.isclose(inter,sum(x*(x-1) for x in counts)/(N*(N-1)),abs_tol=1e-12)
 minj=j(max(0,2*k-p),k);ki=kun(inter,k,p)
 within.append(dict(dataset=d,k=k,method_id=m,n_folds=N,p=p,k_over_p=k/p,distinct_subsets=len(c),modal_subset_freq=max(c.values())/N,mean_within_jaccard=ij,minimum_possible_jaccard=minj,all_features=k==p))
 chance.append(dict(dataset=d,k=k,method_id=m,p=p,n=N,mean_intersection=inter,mean_kuncheva=ki,mean_jaccard=ij))
 extra.append(dict(dataset=d,k=k,method_id=m,p=p,distinct_subsets=len(c),always_selected_features=sum(x==N for x in counts),selected_at_least_90pct=sum(x>=.9*N for x in counts),never_selected_features=sum(x==0 for x in counts),exact_subset_agreement=h[k]/den,mean_jaccard=ij,mean_kuncheva=ki,mean_auc=st.mean(x[2][4] for x in v.values())))
 for i,n in sorted(h.items()):hist.append(dict(dataset=d,k=k,method_id=m,intersection=i,unordered_pairs=n,fraction=n/den))
for d,k in sorted({(d,k) for d,k,m in g}):
 p=len(U[d]);pf=g[d,k,'M6'];N=len(pf)
 for m in ['M2','M3']:
  b=g[d,k,m];h=Counter((pf[x][0]&b[x][0]).bit_count() for x in keys)
  eq=[x for x in keys if pf[x][0]==b[x][0]];ne=keys-set(eq)
  between.append(dict(dataset=d,k=k,comparator=m,n_folds=N,mean_jaccard=math.fsum(n*j(i,k) for i,n in h.items())/N,identical_subset_fraction=len(eq)/N,different_subset_count=len(ne),p=p,k_over_p=k/p))
  extra_between.append(dict(dataset=d,k=k,comparator=m,mean_kuncheva=kun(sum(i*n for i,n in h.items())/N,k,p),same_subset_count=len(eq),same_order_count=sum(pf[x][1]==b[x][1] for x in eq),same_subset_auc_diff_gt_1e_minus12_count=sum(abs(pf[x][2][4]-b[x][2][4])>1e-12 for x in eq),same_subset_any_original_metric_diff_count=sum(any(abs(u-v)>1e-12 for u,v in zip(pf[x][2][:5],b[x][2][:5])) for x in eq)))
  for key in sorted(eq):
   if any(abs(u-v)>1e-12 for u,v in zip(pf[key][2][:5],b[key][2][:5])):
    discrepant.append(dict(dataset=d,k=k,comparator=m,repeat=key[0],outer_fold=key[1],same_order=pf[key][1]==b[key][1],pf_auc=pf[key][2][4],comparator_auc=b[key][2][4],auc_difference=pf[key][2][4]-b[key][2][4],changed_original_metrics=";".join(met for met,u,v in zip(metrics[:5],pf[key][2],b[key][2]) if abs(u-v)>1e-12)))
  for jmet,met in enumerate(metrics):
   for label,group in [('same_subset',eq),('different_subset',ne)]:
    conditional.append(dict(dataset=d,k=k,comparator=m,metric=met,subset_group=label,n=len(group),mean_pf_minus_comparator=st.mean(pf[x][2][jmet]-b[x][2][jmet] for x in group) if group else None))
 for m in methods:
  if k==10:continue
  a1,a2=sorted([k,10]);l=g[d,a1,m];h=g[d,a2,m]
  nested.append(dict(dataset=d,k_small=a1,k_large=a2,method_id=m,matched_keys=N,nested_fraction=sum((l[x][0]&h[x][0])==l[x][0] for x in keys)/N,ordered_prefix_fraction=sum(l[x][1]==h[x][1][:a1] for x in keys)/N))
checks=[]
def compare(rows,n,keys):
 def key(r):return tuple(str(r[k]) for k in keys)
 old={key(x):x for x in read(n)};assert len(old)==len(rows),(n,len(old),len(rows))
 for r in rows:
  o=old[key(r)]
  for k,v in r.items():
   if k in keys:continue
   ok=o[k]=='' if v is None else str(v)==o[k] if isinstance(v,bool) else math.isclose(float(v),float(o[k]),abs_tol=2e-12,rel_tol=1e-10)
   checks.append(dict(table=n,key='|'.join(key(r)),field=k,reference=o[k],recomputed=v,match=ok))
compare(freq,'feature_frequencies.csv',['dataset','k','method_id','feature']);compare(within,'within_method_stability.csv',['dataset','k','method_id']);compare(chance,'chance_corrected_stability.csv',['dataset','k','method_id']);compare(between,'between_method_overlap.csv',['dataset','k','comparator']);compare(conditional,'conditional_metric_differences.csv',['dataset','k','comparator','metric','subset_group'])
budget=[]
for k in sorted({k for d,k,m in g}):
 for m in methods:
  x=[v for v in extra if v['k']==k and v['method_id']==m];valid=[v['mean_kuncheva'] for v in x if v['mean_kuncheva'] is not None]
  budget.append(dict(k=k,method_id=m,n_datasets=len(x),n_kuncheva_defined=len(valid),mean_jaccard=st.mean(v['mean_jaccard'] for v in x),mean_kuncheva=st.mean(valid) if valid else None,mean_exact_subset_agreement=st.mean(v['exact_subset_agreement'] for v in x),mean_auc=st.mean(v['mean_auc'] for v in x)))
assoc=[]
for m in methods:
 a10=[v for v in extra if v['k']==10 and v['method_id']==m]
 for field in ['mean_jaccard','mean_kuncheva','exact_subset_agreement']:
  assoc.append(dict(method_id=m,k=10,variable=field,outcome='mean_auc',n_datasets=len(a10),spearman_rho=float(spearmanr([v[field] for v in a10],[v['mean_auc'] for v in a10]).statistic)))
for n,rows in [('rsa11_field_checks.csv',checks),('rsa11_stability_details.csv',extra),('rsa11_intersection_histograms.csv',hist),('rsa11_between_details.csv',extra_between),('rsa11_budget_summary.csv',budget),('rsa11_cross_budget_nesting.csv',nested),('rsa11_stability_auc_associations.csv',assoc),('rsa11_same_subset_metric_exceptions.csv',discrepant)]:write(n,rows)
summary=dict(input_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),selector_records=99000,m1_records=n_m1,configurations=len(g),within_unordered_pairs=len(g)*math.comb(1000,2),matched_between_records=len(between)*1000,field_checks=len(checks),field_mismatches=sum(not r['match'] for r in checks),undefined_kuncheva=sum(x['mean_kuncheva'] is None for x in chance),primary_same_subset_counts={m:sum(x['same_subset_count'] for x in extra_between if x['k']==10 and x['comparator']==m) for m in ['M2','M3']},primary_same_subset_auc_discrepancies={m:sum(x['same_subset_auc_diff_gt_1e_minus12_count'] for x in extra_between if x['k']==10 and x['comparator']==m) for m in ['M2','M3']},primary_same_subset_any_metric_discrepancies={m:sum(x['same_subset_any_original_metric_diff_count'] for x in extra_between if x['k']==10 and x['comparator']==m) for m in ['M2','M3']},training_runs=0,historical_membership_verified=False)
(a.out/'rsa11_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
assert summary['field_mismatches']==0
