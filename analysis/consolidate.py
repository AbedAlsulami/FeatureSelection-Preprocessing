"""Read-only consolidation. No training, original inputs never modified.
Usage: python consolidate.py --topk PATH --naive PATH --out DIRECTORY
Requires pandas, openpyxl, numpy.
"""
import argparse,hashlib,io,json,zipfile
from pathlib import Path
import pandas as pd
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--topk',type=Path,required=True)
p.add_argument('--naive',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
metrics=['accuracy','sensitivity','specificity','f1','auc']
method_id={'naive':'M1','entropy':'M2','gini':'M3','proposed':'M6'}
key=['repeat','outer_fold']
expected={(r,f) for r in range(100) for f in range(10)}
frames=[];reps=[];audit=[];sources=[]
for path in [a.topk,a.naive]:
 with zipfile.ZipFile(path) as z:
  assert z.testzip() is None
  sources.append({'archive':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size})
  for n in sorted(z.namelist()):
   if not n.endswith('.xlsx'):continue
   raw=z.read(n)
   if path==a.naive:
    dataset=Path(n).name.split('_naive_')[0];method='naive';k=None
   else:
    _,dataset,method,kpart,_=n.split('/');k=int(kpart[1:])
   with pd.ExcelFile(io.BytesIO(raw)) as x:
    f=pd.read_excel(x,sheet_name='Outer_Folds');r=pd.read_excel(x,sheet_name='Metrics')
    pair_keys=list(zip(f.repeat,f.outer_fold))
    assert len(f)==1000 and len(set(pair_keys))==1000 and set(pair_keys)==expected
    assert len(r)==100 and set(r.repeat)==set(range(100))
    assert f.method.eq(method).all() and f.config_signature.nunique()==1
    assert f[metrics].notna().all().all() and ((f[metrics]>=0)&(f[metrics]<=1)).all().all()
    assert np.allclose(f.groupby('repeat')[metrics].mean().sort_index(),r.set_index('repeat')[metrics].sort_index(),rtol=0,atol=1e-12)
    assert f.n_selected.eq(f.selected_features.map(lambda s:len(set(json.loads(s))))).all()
    if k is not None:assert f.n_selected.eq(k).all()
    if method!='naive':
     cols=['selected_features','alpha','beta','gamma']
     sel=pd.read_excel(x,sheet_name='Selected_Features').set_index(key).sort_index()
     assert sel[cols].equals(f.set_index(key).sort_index()[cols])
   scope='main' if k is None or k==10 else 'sensitivity_additional'
   for df in (f,r):
    df['dataset']=dataset;df['method_id']=method_id[method];df['method']=method;df['k']=k;df['scope']=scope
   f['source_member']=n;f['source_sha256']=hashlib.sha256(raw).hexdigest()
   # Preserve missing baseline inner metrics as missing; not evidence of a tuned baseline.
   f['balanced_accuracy']=(f.sensitivity+f.specificity)/2
   r['balanced_accuracy']=(r.sensitivity+r.specificity)/2
   frames.append(f);reps.append(r[['dataset','method_id','method','k','scope','repeat']+metrics+['balanced_accuracy','inner_accuracy']])
   audit.append({'dataset':dataset,'method_id':method_id[method],'k':k,'scope':scope,'source_member':n,'sha256':hashlib.sha256(raw).hexdigest(),'fold_rows':len(f),'repeat_rows':len(r),'signature':f.config_signature.iloc[0],'inner_accuracy_available':int(f.inner_accuracy.notna().sum()),'verified':'structural only'})
fold=pd.concat(frames,ignore_index=True);rep=pd.concat(reps,ignore_index=True);main=fold[fold.scope=='main'];assert len(main)==40000 and len(fold)==109000 and len(rep)==10900
assert main.groupby(['dataset','method_id']).size().eq(1000).all() and len(main.groupby(['dataset','method_id']))==40
checks=[]
for dataset,g in main.groupby('dataset'):
 ref=g[g.method_id=='M6'].set_index(key).sort_index()
 for mid,h in g.groupby('method_id'):
  c=h.set_index(key).sort_index()
  eq=c.index.equals(ref.index);sizes=c[['n_train','n_test']].equals(ref[['n_train','n_test']])
  checks.append(dict(dataset=dataset,method_id=mid,keys_equal=eq,fold_sizes_equal=sizes,exact_membership_verified=False))
  assert eq and sizes
fold.to_csv(a.out/'all_outer_folds.csv.gz',index=False,compression={'method':'gzip','mtime':0})
rep.to_csv(a.out/'all_repeat_metrics.csv',index=False)
pd.DataFrame(audit).to_csv(a.out/'workbook_manifest.csv',index=False)
pd.DataFrame(checks).to_csv(a.out/'pairing_checks.csv',index=False)
summary=main.groupby(['dataset','method_id'])[metrics+['balanced_accuracy']].mean().reset_index()
summary.to_csv(a.out/'main_descriptive_means.csv',index=False)
delta=summary.set_index(['dataset','method_id']);contrast=[]
for ds in sorted(main.dataset.unique()):
 for mid in ['M1','M2','M3']:
  for met in metrics+['balanced_accuracy']:
   contrast.append({'dataset':ds,'comparator':mid,'metric':met,'PF_minus_comparator':delta.loc[(ds,'M6'),met]-delta.loc[(ds,mid),met]})
pd.DataFrame(contrast).to_csv(a.out/'main_descriptive_contrasts.csv',index=False)
(a.out/'source_archives.json').write_text(json.dumps(sources,indent=2))
print(json.dumps({'workbooks':len(audit),'datasets':main.dataset.nunique(),'main_workbooks':40,'additional_sensitivity_workbooks':69,'main_fold_rows':len(main),'total_fold_rows':len(fold),'repeat_rows':len(rep),'pairing_checks':len(checks),'training_runs':0},indent=2))
