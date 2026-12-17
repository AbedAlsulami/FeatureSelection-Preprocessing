"""Reconstruct the declared truncated configuration signature from supplied CSV bytes and static source.
Matching a candidate version does not prove that software was installed or executed.
Usage: python verify_config_signatures.py --upload ../upload --manifest ../PeerJ_RSA02_Results_Consolidation_V0.1.0/results/workbook_manifest.csv --out results/config_signature_checks.csv
"""
import argparse,zipfile,ast,hashlib,json,pandas as pd
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--upload',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
z=zipfile.ZipFile(a.upload/'PeerJ_TopK_10_Jupyter_Scripts.zip');data=zipfile.ZipFile(a.upload/'PeerJ Datasets.zip')
w=pd.read_csv(a.manifest);w=w[w.scope=='main'];versions=[f'1.{m}.{p}' for m in range(3,10) for p in range(8)];rows=[]
for n in sorted(z.namelist()):
 if not n.endswith('.py'):continue
 ds=Path(n).stem;t=ast.parse(z.read(n));c=next(ast.literal_eval(x.value) for x in t.body if isinstance(x,ast.Assign) and any(isinstance(j,ast.Name) and j.id=='DATASET_CONFIG' for j in x.targets))
 fname=c['file'].replace('(1)','');candidates=[x for x in data.namelist() if Path(x).name==fname]
 if not candidates and ds=='telco_churn':candidates=[x for x in data.namelist() if 'Telco' in x]
 assert len(candidates)==1
 h=hashlib.sha256(data.read(candidates[0])).hexdigest()
 for method,mid in [('naive','M1'),('entropy','M2'),('gini','M3'),('proposed','M6')]:
  sig=w.loc[(w.dataset==ds)&(w.method_id==mid),'signature'].iloc[0]
  config=dict(csv_sha256=h,target=c['target'],positive=str(c['positive']),method=method,exclude=c['exclude'],continuous=c['continuous'],outer=10,inner=10,top_k=10,bins=5,group_duplicates=c['group_duplicates'],pf_formula='(IG**alpha+GG**beta)**gamma')
  matches=[v for v in versions if hashlib.sha256(json.dumps(dict(config,sklearn_version=v),sort_keys=True).encode()).hexdigest()[:16]==sig]
  rows.append(dict(dataset=ds,method_id=mid,csv_member=candidates[0],csv_sha256=h,reported_signature=sig,matching_versions=';'.join(matches),unique_candidate_match=len(matches)==1,actual_execution_verified=False))
out=pd.DataFrame(rows);out.to_csv(a.out,index=False);print(len(out),out.unique_candidate_match.sum(),out.matching_versions.unique())
