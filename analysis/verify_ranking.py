"""Read-only rank replay of selected outer folds. No classifier fit, training, prediction
or optimization. Recovered functions are loaded as AST definitions only, with explicit
allowlist and supplied dependencies. Preprocessing is fitted on replayed training rows.
Usage: python verify_ranking.py --upload PATH --folds CSV.GZ --out PATH
"""
import argparse, ast, hashlib, io, json, zipfile, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OrdinalEncoder
p=argparse.ArgumentParser();p.add_argument('--upload',type=Path,required=True);p.add_argument('--folds',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
top=zipfile.ZipFile(a.upload/'PeerJ_TopK_10_Jupyter_Scripts.zip');orig=zipfile.ZipFile(a.upload/'PeerJ_40_}code.zip');data=zipfile.ZipFile(a.upload/'PeerJ Datasets.zip')
F=['clean_frame','transform_pair','impurities','gain_components','rank_scores','feature_indices']
methods={'M1':'naive','M2':'entropy','M3':'gini','M6':'proposed'}
keys=[(0,0),(1,1),(25,2),(50,5),(99,9)]
def tree(z,n):return ast.parse(z.read(n))
def conf(t):return next(ast.literal_eval(x.value) for x in t.body if isinstance(x,ast.Assign) and any(isinstance(j,ast.Name) and j.id=='DATASET_CONFIG' for j in x.targets))
def functions(t):
 d={n.name:n for n in t.body if isinstance(n,ast.FunctionDef) and n.name in F};assert set(d)==set(F)
 return d
def fid(n):return hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest()
def load(t):
 d=functions(t);ns={k:globals()[k] for k in ['np','pd','warnings','ColumnTransformer','SimpleImputer','Pipeline','KBinsDiscretizer','OrdinalEncoder']}
 exec(compile(ast.Module(body=list(d.values()),type_ignores=[]),'<allowlisted source functions>','exec'),ns)
 return ns
def independent_gain(x,y):
 # Algebraic contingency count implementation using index masks, independent of recovered impurity function.
 yy,yi=np.unique(y,return_inverse=True);assert len(yy)==2
 def entropy(counts):
  q=counts/counts.sum();q=q[q>0];return -(q*np.log2(q)).sum()
 def gini(counts):
  q=counts/counts.sum();return 1-(q*q).sum()
 base=np.bincount(yi,minlength=2);result=[]
 for j in range(x.shape[1]):
  _,idx=np.unique(x[:,j],return_inverse=True)
  c=np.zeros((idx.max()+1,2),dtype=int);np.add.at(c,(idx,yi),1)
  h=entropy(base)-sum(v.sum()/len(y)*entropy(v) for v in c)
  g=gini(base)-sum(v.sum()/len(y)*gini(v) for v in c)
  result.append((max(h,0.),max(g,0.)))
 return np.array(result).T
f=pd.read_csv(a.folds,low_memory=False);f=f[f.scope.eq('main')];assert len(f)==40000
grid_a=[.01,.1,.25,.5,.75,.9,.95,1.];grid_b=[.01,.1,.2,.25,.3,.35,.45,.5]
rows=[];static=[];checks=[];raw_hashes=[]
for n in sorted(top.namelist()):
 if not n.endswith('.py'):continue
 ds=Path(n).stem; t=tree(top,n);c=conf(t); tf=functions(t)
 for m,method in methods.items():
  member=f'{method}/{ds}.py'; ot=tree(orig,member);of=functions(ot);oc=conf(ot)
  static.append(dict(dataset=ds,method=m,config_equal=oc==c,**{name+'_equal':fid(of[name])==fid(tf[name]) for name in F},standalone_sha256=hashlib.sha256(orig.read(member)).hexdigest(),topk_sha256=hashlib.sha256(top.read(n)).hexdigest()))
 fname=c['file'].replace('(1)','');candidates=[x for x in data.namelist() if Path(x).name==fname]
 if not candidates and ds=='telco_churn':candidates=[x for x in data.namelist() if 'Telco' in x]
 assert len(candidates)==1;raw=data.read(candidates[0]);raw_hashes.append(dict(dataset=ds,member=candidates[0],sha256=hashlib.sha256(raw).hexdigest()))
 df=pd.read_csv(io.BytesIO(raw),low_memory=False);y=df[c['target']].to_numpy();x=df.drop(columns=[c['target']]+c['exclude'])
 topns=load(t);cleaned=topns['clean_frame'](x);groups=pd.util.hash_pandas_object(cleaned.fillna('__MISSING__').astype(str),index=False).to_numpy()
 for rep,fold in keys:
  cv=StratifiedGroupKFold(n_splits=10,shuffle=True,random_state=rep) if c['group_duplicates'] else StratifiedKFold(n_splits=10,shuffle=True,random_state=rep)
  tr,te=list(cv.split(x,y,groups if c['group_duplicates'] else None))[fold]
  for family in ['topk','standalone']:
   # Standalone functions are shared across four methods when AST fingerprint confirms it.
   if family=='topk':ns=topns
   else:
    members=[functions(tree(orig,f'{m}/{ds}.py')) for m in methods.values()]
    assert all(all(fid(d[k])==fid(members[0][k]) for k in F) for d in members)
    ns=load(tree(orig,f'proposed/{ds}.py'))
   try:
    # local dependencies may differ from historical candidate version and sample membership is not authenticated.
    with warnings.catch_warnings():
     warnings.simplefilter('ignore')
     aa,bb,names=ns['transform_pair'](x.iloc[tr],x.iloc[te],5,c['continuous'])
    gains=ns['gain_components'](aa,y[tr]);ref=independent_gain(aa,y[tr]);err=float(np.max(np.abs(np.array(gains)-ref)))
    assert err<1e-12
    checks.append(dict(dataset=ds,repeat=rep,fold=fold,family=family,max_gain_error=err,finite_nonnegative=bool(np.isfinite(aa).all() and np.isfinite(bb).all() and aa.min()>=0 and bb.min()>=0),status='OK',error=''))
   except Exception as e:
    checks.append(dict(dataset=ds,repeat=rep,fold=fold,family=family,max_gain_error=np.nan,finite_nonnegative=False,status='ERROR',error=str(e)))
    for m in methods:rows.append(dict(dataset=ds,repeat=rep,fold=fold,family=family,method=m,status='ERROR',ordered_match=False,set_match=False,jaccard=np.nan,recorded_parameter='',error=str(e)))
    continue
   for m,method in methods.items():
    r=f[(f.dataset==ds)&(f.repeat==rep)&(f.outer_fold==fold)&(f.method_id==m)].iloc[0]
    params=(float(r.alpha),float(r.beta),float(r.gamma)) if m=='M6' else None
    if params:assert params[0] in grid_a and params[1] in grid_b and params[2]==.01
    idx=np.arange(len(names)) if m=='M1' else ns['feature_indices'](gains,method,10,params)
    predicted=[names[i] for i in idx];recorded=json.loads(r.selected_features)
    assert len(predicted)==len(recorded)
    ss=set(predicted);rs=set(recorded)
    rows.append(dict(dataset=ds,repeat=rep,fold=fold,family=family,method=m,status='OK',ordered_match=predicted==recorded,set_match=ss==rs,jaccard=len(ss&rs)/len(ss|rs),recorded_parameter=str(params or ''),error=''))
 print(ds,flush=True)
for name,r in [('static_source_comparison',static),('ranking_replay',rows),('gain_reference_checks',checks),('dataset_hashes',raw_hashes)]:pd.DataFrame(r).to_csv(a.out/(name+'.csv'),index=False)
r=pd.DataFrame(rows);st=pd.DataFrame(static);g=pd.DataFrame(checks)
agg=r.groupby(['family','method']).agg(attempted=('status','size'),successful=('status',lambda x:(x=='OK').sum()),ordered_matches=('ordered_match','sum'),set_matches=('set_match','sum'),mean_jaccard_successful=('jaccard','mean')).reset_index();agg.to_csv(a.out/'ranking_summary.csv',index=False)
summary={'datasets':len(raw_hashes),'preselected_keys':keys,'replayed_outer_folds':len(raw_hashes)*len(keys),'source_comparisons':len(st),'gain_checks_attempted':len(g),'gain_checks_passed':int(g.status.eq('OK').sum()),'max_gain_error':float(g.max_gain_error.max()),'local_sklearn':sklearn.__version__,'classifier_fits':0,'parameter_searches':0,'actual_membership_verified':False,'historical_execution_verified':False}
(a.out/'summary.json').write_text(json.dumps(summary,indent=2))
print(agg.to_string(index=False));print(json.dumps(summary,indent=2))
