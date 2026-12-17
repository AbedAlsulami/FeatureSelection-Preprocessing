"""Read-only audit of original all-method timing workbooks and declared implementation.
No model execution, no cross-archive timing ratios."""
import argparse,ast,csv,gzip,hashlib,io,json,math,statistics as st,zipfile
from pathlib import Path
from collections import defaultdict
import openpyxl
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--workbooks',type=Path,required=True);p.add_argument('--folds',type=Path,required=True);p.add_argument('--standalone',type=Path,required=True);p.add_argument('--topk',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('analysis/data'));a=p.parse_args();D=a.out
def read(n):
 with (D/n).open() as f:return list(csv.DictReader(f))
def write(n,rows):
 with (D/n).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
met=['accuracy','sensitivity','specificity','f1','auc'];methods=['M1','M2','M3','M6']
ref={(r['dataset'],r['method_id']):r for r in read('main_runtime.csv')}
g=defaultdict(dict)
with gzip.open(a.folds,'rt') as f:
 for r in csv.DictReader(f):
  if r['scope']=='main':g[r['dataset'],r['method_id']][int(r['repeat']),int(r['outer_fold'])]=tuple(float(r[t]) for t in met)
assert len(g)==40 and all(len(q)==1000 for q in g.values())
checks=[];rows=[];timing={};manifest=[];metric_checks=0
def eq(x,y):return math.isclose(x,y,abs_tol=1e-10,rel_tol=1e-10)
with zipfile.ZipFile(a.workbooks) as z:
 for (d,m),r in sorted(ref.items()):
  raw=z.read(r['source']);w=openpyxl.load_workbook(io.BytesIO(raw),read_only=True,data_only=True);rs=w['Outer_Folds'].values;header=next(rs);t={};nonmissing=0
  for v in rs:
   q=dict(zip(header,v));key=int(q['repeat']),int(q['outer_fold']);assert key in g[d,m] and key not in t
   for j,metric in enumerate(met):
    assert math.isclose(float(q[metric]),g[d,m][key][j],abs_tol=1e-12,rel_tol=0),(d,m,key,metric);metric_checks+=1
   val=float(q['elapsed_seconds']);assert math.isfinite(val) and val>=0;t[key]=val
   nonmissing+=int(q['inner_accuracy'] not in (None,''))
  w.close();assert set(t)==set(g[d,m]);timing[d,m]=t
  v=list(t.values());quant=np.quantile(v,[.25,.5,.75,.95])
  row=dict(dataset=d,method_id=m,source=r['source'],n_folds=len(v),total_seconds=math.fsum(v),mean_seconds=st.mean(v),median_seconds=st.median(v),q25=float(quant[0]),q75=float(quant[2]),inner_accuracy_nonmissing=nonmissing,p95_seconds=float(quant[3]),min_seconds=min(v),max_seconds=max(v),zero_seconds=sum(x==0 for x in v))
  for k in ['n_folds','total_seconds','mean_seconds','median_seconds','q25','q75','inner_accuracy_nonmissing']:
   checks.append(dict(dataset=d,method_id=m,field=k,stored=r[k],recomputed=row[k],match=eq(float(r[k]),row[k])))
  rows.append(row);manifest.append(dict(dataset=d,method_id=m,source=r['source'],sha256=hashlib.sha256(raw).hexdigest(),records=len(v)))
assert len(rows)==40 and metric_checks==200000
ds=sorted({d for d,m in ref}); totals=[]; contrasts=[]
for m in methods:
 x=[r for r in rows if r['method_id']==m];total=math.fsum(r['total_seconds'] for r in x)
 totals.append(dict(method_id=m,total_seconds=total,total_hours=total/3600,mean_seconds=total/10000,median_dataset_mean=st.median(r['mean_seconds'] for r in x),min_dataset_mean=min(r['mean_seconds'] for r in x),max_dataset_mean=max(r['mean_seconds'] for r in x),mean_auc=st.mean(st.mean(v[4] for v in g[d,m].values()) for d in ds)))
for d in ds:
 pf=timing[d,'M6'];v=st.mean(pf.values());auc=st.mean(x[4] for x in g[d,'M6'].values())
 for m in methods[:-1]:
  b=timing[d,m];bv=st.mean(b.values());ba=st.mean(x[4] for x in g[d,m].values())
  contrasts.append(dict(dataset=d,comparator=m,pf_mean_s=v,comparator_mean_s=bv,ratio_of_means=v/bv,pf_minus_reference_s=v-bv,auc_difference=auc-ba,pf_slower_records=sum(pf[k]>b[k] for k in pf),pf_faster_records=sum(pf[k]<b[k] for k in pf),pf_equal_records=sum(pf[k]==b[k] for k in pf)))
# Static confirmation: all 50 scripts declare the same loop topology and nominal lists.
source=[]
for family,path in [('standalone',a.standalone),('topk',a.topk)]:
 with zipfile.ZipFile(path) as z:
  for m in sorted(z.namelist()):
   if not m.endswith('.py'):continue
   raw=z.read(m);tree=ast.parse(raw);fn={x.name:x for x in tree.body if isinstance(x,ast.FunctionDef)}
   constants={}
   for x in tree.body:
    if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and x.targets[0].id in ['ALPHAS','BETAS','OUTER_FOLDS','INNER_FOLDS','REPEATS']:
     constants[x.targets[0].id]=ast.literal_eval(x.value)
   r=fn['run'];unparse=ast.unparse(r)
   assert len(constants['ALPHAS'])==len(constants['BETAS'])==8
   assert (constants['REPEATS'],constants['OUTER_FOLDS'],constants['INNER_FOLDS'])==(100,10,10)
   for frag in ['for alpha in ALPHAS:', 'for beta in BETAS:', 'params = (alpha, beta, GAMMAS[0])','for a, b, ya, yb, gains in cache:',"if method != 'proposed':",'cache.append((a, b, ya, yb, gain_components(a, ya)))','t0 = time.perf_counter()', 'elapsed_seconds=time.perf_counter() - t0']:
    assert frag in unparse,(family,m,frag)
   assert 'np.argsort(-score, kind=\'stable\')' in ast.unparse(fn['feature_indices'])
   assert 'impurities(y[inverse == v])' in ast.unparse(fn['gain_components'])
   source.append(dict(family=family,member=m,sha256=hashlib.sha256(raw).hexdigest(),alpha_count=8,beta_count=8,canonical_gamma=True,inner_folds=10,outer_folds=10,repeats=100,pf_cache=True,fixed_method_inner_loop=True,elapsed_timer_present=True))
assert len(source)==50
write('rsa14_field_checks.csv',checks);write('rsa14_runtime_details.csv',rows);write('rsa14_runtime_totals.csv',totals);write('rsa14_runtime_contrasts.csv',contrasts);write('rsa14_workbook_hashes.csv',manifest);write('rsa14_source_checks.csv',source)
pf=totals[-1]
result=dict(workbook_archive_sha256=hashlib.sha256(a.workbooks.read_bytes()).hexdigest(),records=sum(r['n_folds'] for r in rows),workbooks=len(rows),metric_fields_crosschecked=metric_checks,field_checks=len(checks),field_mismatches=sum(not r['match'] for r in checks),source_scripts=len(source),zero_durations=sum(r['zero_seconds'] for r in rows),totals=totals,ratios={m:pf['total_seconds']/totals[j]['total_seconds'] for j,m in enumerate(methods[:-1])},pf_slower_dataset_means={m:sum(r['ratio_of_means']>1 for r in contrasts if r['comparator']==m) for m in methods[:-1]},declared_pf_fits=10000*(64*10+1),hypothetical_pf_fits=10000*(512*10+1),declared_fixed_fits_per_method=10000*11,training_runs=0,historical_execution_verified=False)
(D/'rsa14_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
assert result['field_mismatches']==0
