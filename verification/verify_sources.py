from pathlib import Path
import ast, hashlib, importlib.util
import numpy as np
root=Path(__file__).resolve().parents[1]
for line in (root/'SHA256SUMS.txt').read_text().splitlines():
    sha,name=line.split('  ',1)
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha,name
files=sorted((root/'experiments').rglob('*.py'))
assert len(files)==50
for f in files+sorted((root/'analysis').glob('*.py')):
    ast.parse(f.read_bytes())
for f in files:
    # Import modules only; no main(), no training or real data.
    spec=importlib.util.spec_from_file_location('source_under_test',f)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    a=np.array([[0,0,0],[0,1,0],[1,0,0],[1,1,0]],dtype=float)
    y=np.array([0,0,1,1])
    gains=mod.gain_components(a,y)
    for method in ('entropy','gini','proposed'):
        params=(.25,.2,.01) if method=='proposed' else None
        idx=mod.feature_indices(gains,method,2,params)
        assert len(idx)==2 and idx[0]==0,(f,method,idx)
    assert np.array_equal(mod.feature_indices(gains,'proposed',3,(.25,.2,.01)),mod.feature_indices(gains,'proposed',3,(.25,.2,1.0)))
print('PASS: 50 source modules; syntax, hashes, synthetic ranking, gamma rank invariance. No research fits.')
