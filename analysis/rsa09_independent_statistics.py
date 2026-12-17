"""RSA09: independent recomputation from RSA02 consolidated folds. No model fits.
Uses csv/gzip + math/statistics, integer-rank enumeration and exact DP.
Requires numpy and scipy for arrays and t-distribution tails only.
"""
from pathlib import Path
import argparse,csv,gzip,hashlib,json,math,statistics as st
from collections import defaultdict,Counter
from itertools import permutations,product
import numpy as np
from scipy.stats import t,chi2
P=argparse.ArgumentParser()
P.add_argument('--input',type=Path,required=True);P.add_argument('--out',type=Path,required=True)
P.add_argument('--reference',type=Path,default=Path(__file__).resolve().parent/'data')
a=P.parse_args();a.out.mkdir(parents=True,exist_ok=True)
metrics=['accuracy','sensitivity','specificity','f1','auc','balanced_accuracy']; methods=['M1','M2','M3','M6'];tol=1e-12
def read(path):
 with path.open(newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
 with (a.out/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def holm(ps):
 out=[None]*len(ps);running=0
 for i,k in enumerate(sorted(range(len(ps)),key=lambda k:ps[k])):
  running=max(running,min(1,(len(ps)-i)*ps[k]));out[k]=running
 return out
def rank2(values,descending=False):
 # Exact integer doubled midranks, including ties.
 order=sorted(range(len(values)),key=lambda i:values[i],reverse=descending);r=[0]*len(order);i=0
 while i<len(order):
  j=i+1
  while j<len(order) and values[order[j]]==values[order[i]]:j+=1
  for k in range(i,j):r[order[k]]=i+1+j
  i=j
 return r
def wtl(d):return sum(v>tol for v in d),sum(abs(v)<=tol for v in d),sum(v< -tol for v in d)
def ci(d,se):
 mu=st.mean(d);q=float(t.ppf(.975,len(d)-1));return mu-q*se,mu+q*se
def exact_friedman(r):
 # With doubled midranks, sum is 20 per block. Track first three sums; fourth follows.
 # All 24 label permutations per block, counting multiplicities for tied ranks.
 arr=np.ones((1,1,1),dtype=np.int64)
 for row in r:
  mx=max(row);shape=tuple(x+mx for x in arr.shape);new=np.zeros(shape,dtype=np.int64)
  for (i,j,k),multiplicity in Counter(p[:3] for p in permutations(row)).items():
   new[i:i+arr.shape[0],j:j+arr.shape[1],k:k+arr.shape[2]]+=arr*multiplicity
  arr=new
 n=len(r);s=np.sum(r,axis=0);obs=int(np.sum((s-5*n)**2));ix=np.indices(arr.shape,sparse=True)
 stat=sum((v-5*n)**2 for v in ix)+(20*n-sum(ix)-5*n)**2
 total=24**n;assert int(arr.sum())==total
 exceed=int(arr[stat>=obs].sum())
 return exceed,total,exceed/total
# Small brute-force check of the DP with and without ties.
for toy in ([[2,4,6,8],[2,4,6,8]], [[2,5,5,8],[3,3,7,7]]):
    obs=sum((sum(c)-10)**2 for c in zip(*toy))
    brute=sum(sum((sum(c)-10)**2 for c in zip(*pair))>=obs for pair in product(*(list(permutations(row)) for row in toy)))
    assert exact_friedman(toy)[:2]==(brute,24**2)
f=defaultdict(dict);n_all=0;max_ba=0
with gzip.open(a.input,'rt',newline='') as src:
 for x in csv.DictReader(src):
  if x['scope']!='main':continue
  n_all+=1;key=x['dataset'],x['method_id'];fold=int(x['repeat']),int(x['outer_fold'])
  assert fold not in f[key];v=[float(x[m]) for m in metrics];b=(v[1]+v[2])/2
  max_ba=max(max_ba,abs(b-v[-1]));assert all(math.isfinite(z) and 0<=z<=1 for z in v)
  v[-1]=b;f[key][fold]=(v,int(x['n_train']),int(x['n_test']))
ds=sorted({d for d,m in f});assert n_all==40000 and len(ds)==10 and len(f)==40 and max_ba<1e-12
expected=set(product(range(100),range(10)))
for key,g in f.items():assert set(g)==expected
for d in ds:
 for k in expected:assert len({f[d,m][k][1:] for m in methods})==1
means={(d,m):[math.fsum(x[0][i] for x in g.values())/len(g) for i in range(6)] for (d,m),g in f.items()}
mr=[dict(dataset=d,method_id=m,**dict(zip(metrics,v))) for (d,m),v in sorted(means.items())]
ranks=[];cross=[];exact=[];fold=[]
for i,met in enumerate(metrics):
 # Previous protocol rounds dataset means to 12 decimals. Integer grid removes
 # floating-point artifacts from sorting absolute paired differences.
 w=[[round(means[d,m][i]*10**12) for m in methods] for d in ds]
 rr=[rank2(row,True) for row in w]
 for j,m in enumerate(methods):ranks.append(dict(metric=met,method_id=m,mean_rank=math.fsum(row[j] for row in rr)/(2*len(ds)),mean_score=math.fsum(row[j] for row in w)/(len(ds)*10**12),n_datasets=len(ds)))
 n=len(ds);k=4;R=[sum(row[j] for row in rr)/2 for j in range(k)]
 uncorrected=12/(n*k*(k+1))*sum(v*v for v in R)-3*n*(k+1)
 correction=1-sum(sum(c**3-c for c in Counter(row).values()) for row in rr)/(n*(k**3-k))
 Q=uncorrected/correction;ex,tot,p=exact_friedman(rr)
 exact.append(dict(metric=met,friedman_chi2=Q,p_asymptotic=float(chi2.sf(Q,3)),exact_exceedance=ex,exact_total=tot,p_exact=p))
 for j,m in enumerate(methods[:-1]):
  dif=[row[-1]-row[j] for row in w];d=[v/10**12 for v in dif]
  nz=[v for v in dif if abs(v)>1];ar=rank2([abs(v) for v in nz]);ob=sum((1 if v>0 else -1)*r for v,r in zip(nz,ar))
  pv=sum(abs(sum(s*r for s,r in zip(signs,ar)))>=abs(ob) for signs in product([-1,1],repeat=len(ar)))/2**len(ar)
  rb=ob/sum(ar) if ar else 0.;lo,hi=ci(d,st.stdev(d)/math.sqrt(n));wins,ties,losses=wtl(d)
  cross.append(dict(metric=met,comparator=m,n_datasets=n,mean_diff=st.mean(d),median_diff=st.median(d),sd_dataset_diff=st.stdev(d),ci95_t_low_exploratory=lo,ci95_t_high_exploratory=hi,signed_rank_p_exact=pv,rank_biserial=rb,wins=wins,ties=ties,losses=losses))
  for dataset in ds:
   pf=f[dataset,'M6'];base=f[dataset,m];diff=[pf[x][0][i]-base[x][0][i] for x in sorted(expected)]
   count=len(diff);mu=st.mean(diff);sd=st.stdev(diff);ratio=st.mean(pf[x][2]/pf[x][1] for x in expected);se=math.sqrt((1/count+ratio)*sd*sd);wins,ties,losses=wtl(diff)
   if sd<=tol:
    assert abs(mu)<=tol;pv=1.;tc=dz=None;lo=hi=mu;status='identical_observed'
   else:tc=mu/se;pv=float(2*t.sf(abs(tc),count-1));lo,hi=ci(diff,se);dz=mu/sd;status='conditional_on_exact_pairing'
   fold.append(dict(dataset=dataset,comparator=m,metric=met,n_pairs=count,mean_diff=mu,sd_fold_diff=sd,mean_test_train_ratio=ratio,corrected_se=se,ci95_low=lo,ci95_high=hi,t_corrected=tc,p_raw=pv,fold_dz_descriptive=dz,win_folds=wins,tie_folds=ties,loss_folds=losses,status=status,exact_membership_verified=False))
for row,pv in zip(cross,holm([x['signed_rank_p_exact'] for x in cross])):row['p_holm_18']=pv
for row,pv in zip(fold,holm([x['p_raw'] for x in fold])):row['p_holm_180']=pv
for row,pv in zip(exact,holm([x['p_exact'] for x in exact])):row['p_holm_exact_6']=pv
checks=[]
def compare(rows,filename,keys,skip=()):
 old={tuple(x[k] for k in keys):x for x in read(a.reference/filename)}
 assert len(old)==len(rows)
 for r in rows:
  key=tuple(r[k] for k in keys);o=old[key]
  for k,v in r.items():
   if k in keys or k in skip:continue
   ov=o[k]
   if v is None:passed=(ov=='');delta=''
   elif isinstance(v,(str,bool)):passed=(str(v)==ov);delta=''
   else:
    delta=abs(float(v)-float(ov));passed=math.isclose(float(v),float(ov),rel_tol=1e-9,abs_tol=3e-12)
   checks.append(dict(table=filename,key='|'.join(key),field=k,reference=ov,recomputed=v,abs_difference=delta,match=passed))
compare(mr,'dataset_means.csv',['dataset','method_id'])
compare(ranks,'average_ranks.csv',['metric','method_id'])
compare(cross,'dataset_level_contrasts.csv',['metric','comparator'])
compare(fold,'conditional_corrected_fold_tests.csv',['dataset','comparator','metric'])
old={x['metric']:x for x in read(a.reference/'friedman_omnibus.csv')}
for x in exact:
 o=old[x['metric']];mc=float(o['p_mc_permutation']);delta=abs(x['p_exact']-mc)
 se=math.sqrt(x['p_exact']*(1-x['p_exact'])/50000)
 x['p_mc_archived']=mc;x['p_holm_mc_archived']=float(o['p_holm_6']);x['mc_abs_difference']=delta;x['mc_se_approx']=se
 for k in ['friedman_chi2','p_asymptotic']:
  diff=abs(x[k]-float(o[k]));checks.append(dict(table='friedman_omnibus.csv',key=x['metric'],field=k,reference=o[k],recomputed=x[k],abs_difference=diff,match=diff<1e-10))
 x['mc_within_4se']=delta<=4*se+1/50001
write('rsa09_field_checks.csv',checks);write('rsa09_exact_friedman.csv',exact);write('rsa09_cross_recomputed.csv',cross);write('rsa09_fold_recomputed.csv',fold)
# Descriptive influence, not a new hypothesis test.
loo=[]
for m in methods[:-1]:
 d={name:means[name,'M6'][4]-means[name,m][4] for name in ds}
 for omit in ds:loo.append(dict(comparator=m,omitted_dataset=omit,mean_auc_difference_pp=100*st.mean(v for k,v in d.items() if k!=omit)))
write('rsa09_auc_leave_one_out.csv',loo)
summ=dict(input_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),n_main_folds=n_all,n_datasets=len(ds),ba_max_abs_difference=max_ba,field_checks=len(checks),field_mismatches=sum(not x['match'] for x in checks),mc_all_within_4se=all(x['mc_within_4se'] for x in exact),exact_friedman_holm_significant=sum(x['p_holm_exact_6']<.05 for x in exact),cross_holm_significant=sum(x['p_holm_18']<.05 for x in cross),conditional_significant=sum(x['p_holm_180']<.05 for x in fold),conditional_favors_pf=sum(x['p_holm_180']<.05 and x['mean_diff']>0 for x in fold),conditional_favors_comparator=sum(x['p_holm_180']<.05 and x['mean_diff']<0 for x in fold),identical_observed=sum(x['status']=='identical_observed' for x in fold),training_runs=0,exact_historical_pairing_verified=False)
(a.out/'rsa09_summary.json').write_text(json.dumps(summ,indent=2));print(json.dumps(summ,indent=2))
