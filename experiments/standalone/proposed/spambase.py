# -*- coding: utf-8 -*-
# SELF-CONTAINED PeerJ experiment | dataset=spambase | method=proposed
# Generated from PeerJ_Final_Local_4_Methods/core.py (same algorithm, no core.py dependency).
# IMPORTANT: Original PF = (IG**alpha + GG**beta)**gamma.
# Notebook settings below control repeats and folds; one Excel file is produced per run.

"""Leakage-safe, binary classification experiment with original gain-combination PF.
PF(j)=(IG(j)**alpha + GG(j)**beta)**gamma, not a powered-impurity gain.
"""
import argparse
import hashlib
import json
import os
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OrdinalEncoder

ALPHAS=(.01,.1,.25,.5,.75,.9,.95,1.)
BETAS=(.01,.1,.2,.25,.3,.35,.45,.5)
GAMMAS=ALPHAS
assert len(ALPHAS)*len(BETAS)*len(GAMMAS)==512


def clean_frame(x):
    x=x.copy().replace(['?',' ?','',' ','NA','N/A'],np.nan)
    for c in x:
        if x[c].dtype=='object':
            numeric=pd.to_numeric(x[c],errors='coerce')
            if numeric.notna().sum()==x[c].notna().sum():
                x[c]=numeric
    return x


def transform_pair(train,test,bins,continuous_names=()):
    """Train-only fit. All outputs finite, nonnegative. Columns remain one per predictor."""
    train,test=clean_frame(train),clean_frame(test)
    if train.columns.duplicated().any():
        raise ValueError('Duplicate feature column names')
    numeric=[c for c in train if pd.api.types.is_numeric_dtype(train[c])]
    categorical=[c for c in train if c not in numeric]
    if continuous_names is not None:
        missing=set(continuous_names)-set(numeric)
        if missing: raise ValueError(f'Continuous columns must be numeric: {missing}')
        continuous=[c for c in numeric if c in continuous_names]
    else:
        continuous=[c for c in numeric if train[c].nunique(dropna=True)>8]
    discrete=[c for c in numeric if c not in continuous]
    blocks=[]
    if continuous:
        blocks.append(('continuous',Pipeline([
            ('impute',SimpleImputer(strategy='median',keep_empty_features=True)),
            ('bins',KBinsDiscretizer(n_bins=bins,encode='ordinal',strategy='quantile'))]),continuous))
    for group,cols in [('discrete',discrete),('categorical',categorical)]:
        if cols:
            blocks.append((group,Pipeline([
                ('impute',SimpleImputer(strategy='most_frequent',keep_empty_features=True)),
                ('encode',OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1))]),cols))
    if not blocks: raise ValueError('No predictors')
    pre=ColumnTransformer(blocks,sparse_threshold=0)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Bins whose width are too small')
        warnings.filterwarnings('ignore',message="The current default behavior, quantile_method='linear'")
        a=np.asarray(pre.fit_transform(train),dtype=float)
        b=np.asarray(pre.transform(test),dtype=float)
    names=continuous+discrete+categorical
    if a.shape[1]!=len(names): raise RuntimeError('Unexpected feature count')
    if len(continuous)<a.shape[1]:
        a[:,len(continuous):]+=1
        b[:,len(continuous):]+=1
    if not (np.isfinite(a).all() and np.isfinite(b).all() and a.min()>=0 and b.min()>=0):
        raise ValueError('Invalid MultinomialNB inputs')
    return a,b,names


def impurities(y):
    _,counts=np.unique(y,return_counts=True)
    p=counts/counts.sum()
    return float(-(p*np.log2(p)).sum()),float(1-np.dot(p,p))


def gain_components(a,y):
    """Compute ordinary IG and Gini gain once for every predictor."""
    h0,g0=impurities(y)
    ig=np.zeros(a.shape[1]);gg=np.zeros(a.shape[1])
    for j in range(a.shape[1]):
        _,inverse,counts=np.unique(a[:,j],return_inverse=True,return_counts=True)
        child_h=child_g=0.
        for v,n in enumerate(counts):
            h,g=impurities(y[inverse==v]); w=n/len(y)
            child_h+=w*h; child_g+=w*g
        ig[j]=h0-child_h;gg[j]=g0-child_g
    # Tiny negative numbers can occur from floating-point cancellation.
    return np.maximum(ig,0.),np.maximum(gg,0.)


def rank_scores(gains,method,params=None):
    ig,gg=gains
    if method=='entropy': return ig
    if method=='gini': return gg
    if method!='proposed': raise ValueError(method)
    alpha,beta,gamma=params
    if not(0<alpha<=1 and 0<beta<=.5 and 0<gamma<=1): raise ValueError('Invalid PF parameters')
    return (ig**alpha+gg**beta)**gamma


def feature_indices(gains,method,k,params=None):
    score=rank_scores(gains,method,params)
    return np.argsort(-score,kind='stable')[:min(k,len(score))]


def fit_predict(a,b,ytr,positive,idx):
    model=MultinomialNB().fit(a[:,idx],ytr)
    pred=model.predict(b[:,idx])
    prob=model.predict_proba(b[:,idx])[:,list(model.classes_).index(positive)]
    return pred,prob


def cli(method):
    p=argparse.ArgumentParser(description=f'PeerJ {method}: local nested CV')
    p.add_argument('--csv',required=True)
    p.add_argument('--target',required=True)
    p.add_argument('--positive',required=True)
    p.add_argument('--output',required=True,help='Prefix for one CSV per repeat')
    p.add_argument('--exclude',nargs='*',default=[],help='IDs, leakage columns, other exclusions')
    p.add_argument('--continuous',nargs='*',default=None,help='Explicit continuous numeric columns; omit for >8-unique heuristic')
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--start-repeat',type=int,default=0)
    p.add_argument('--outer',type=int,default=10)
    p.add_argument('--inner',type=int,default=10)
    p.add_argument('--top-k',type=int,default=10)
    p.add_argument('--bins',type=int,default=5)
    p.add_argument('--group-duplicates',action='store_true',help='Keep identical predictor vectors together in outer and inner folds')
    args=p.parse_args()
    if args.repeats<1 or args.start_repeat<0 or min(args.outer,args.inner,args.bins)<2 or args.top_k<1:
        p.error('Invalid configuration')
    df=pd.read_csv(args.csv,low_memory=False)
    if args.target not in df: p.error('Target not found')
    if args.target in args.exclude: p.error('Target cannot be excluded')
    if set(args.exclude)-set(df): p.error('Excluded columns not found')
    if df[args.target].isna().any(): p.error('Missing target values: decide exclusion policy')
    values=list(pd.unique(df[args.target]))
    positive=next((v for v in values if str(v)==args.positive),None)
    if positive is None: p.error(f'Positive label not found; labels={values}')
    run(df,args.target,positive,method,args)


def run(df,target,positive,method,args):
    x=df.drop(columns=[target]+args.exclude)
    y=df[target].to_numpy()
    classes,counts=np.unique(y,return_counts=True)
    if len(classes)!=2 or positive not in classes: raise ValueError('Binary target required')
    if min(counts)<args.outer: raise ValueError('Not enough minority examples for outer CV')
    if set(args.continuous or [])-set(x): raise ValueError('Unknown continuous columns')
    if args.top_k>len(x.columns) and method!='naive':
        warnings.warn(f'top-k={args.top_k} exceeds {len(x.columns)} available predictors; using all predictors')
    groups=None
    if args.group_duplicates:
        # Hash predictors only, never the target; same vector with different labels remains in one group.
        cleaned=clean_frame(x).fillna('__MISSING__').astype(str)
        groups=pd.util.hash_pandas_object(cleaned,index=False).to_numpy()
        if len(np.unique(groups))<args.outer: raise ValueError('Too few distinct predictor groups')
        print(f'Grouping {len(x)} records into {len(np.unique(groups))} unique predictor groups',flush=True)
    prefix=Path(args.output);prefix.parent.mkdir(parents=True,exist_ok=True)
    config=dict(csv_sha256=hashlib.sha256(Path(args.csv).read_bytes()).hexdigest(),target=target,
                positive=str(positive),method=method,exclude=args.exclude,continuous=args.continuous,
                outer=args.outer,inner=args.inner,top_k=args.top_k,bins=args.bins,group_duplicates=args.group_duplicates,
                pf_formula='(IG**alpha+GG**beta)**gamma',sklearn_version=__import__('sklearn').__version__)
    signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]
    # One resumable checkpoint for this dataset/method, not 100 per-repeat files.
    dest=prefix.parent/f'{prefix.stem}_checkpoint.csv'
    if dest.exists():
        previous=pd.read_csv(dest)
        if not previous['config_signature'].eq(signature).all():
            raise ValueError(f'Checkpoint settings mismatch: {dest}. Move it before changing settings.')
        done=previous.groupby('repeat').size()
        if any(n!=args.outer for n in done):
            raise ValueError(f'Incomplete repeat in checkpoint: {dest}')
        completed=set(int(r) for r in done.index)
    else:
        completed=set()
    for rep in range(args.start_repeat,args.start_repeat+args.repeats):
        if rep in completed:
            print(f'Already completed repeat {rep}; skipping',flush=True)
            continue
        rows=[]
        outer_cv=(StratifiedGroupKFold(n_splits=args.outer,shuffle=True,random_state=rep)
                  if args.group_duplicates else StratifiedKFold(n_splits=args.outer,shuffle=True,random_state=rep))
        for fold,(ti,vi) in enumerate(outer_cv.split(x,y,groups)):
            t0=time.perf_counter()
            xt,xv=x.iloc[ti],x.iloc[vi];yt,yv=y[ti],y[vi]
            if min(np.unique(yt,return_counts=True)[1])<args.inner:
                raise ValueError('Not enough minority examples for inner CV')
            best_params=None;best_accuracy=np.nan
            if method=='proposed':
                inner=(StratifiedGroupKFold(n_splits=args.inner,shuffle=True,random_state=rep)
                       if args.group_duplicates else StratifiedKFold(n_splits=args.inner,shuffle=True,random_state=rep))
                cache=[]
                inner_groups=groups[ti] if groups is not None else None
                for it,iv in inner.split(xt,yt,inner_groups):
                    a,b,_=transform_pair(xt.iloc[it],xt.iloc[iv],args.bins,args.continuous)
                    ya,yb=yt[it],yt[iv]
                    if len(np.unique(ya))!=2: raise ValueError('Inner training fold contains one class; revise group split')
                    cache.append((a,b,ya,yb,gain_components(a,ya)))
                for alpha in ALPHAS:
                    for beta in BETAS:
                        params=(alpha,beta,GAMMAS[0])
                        scores=[]
                        for a,b,ya,yb,gains in cache:
                            idx=feature_indices(gains,'proposed',args.top_k,params)
                            pred,_=fit_predict(a,b,ya,positive,idx)
                            scores.append(accuracy_score(yb,pred))
                        score=float(np.mean(scores))
                        if best_params is None or score>best_accuracy+1e-12:
                            best_params,best_accuracy=params,score
            if method != 'proposed':
                inner=(StratifiedGroupKFold(n_splits=args.inner,shuffle=True,random_state=rep)
                       if args.group_duplicates else StratifiedKFold(n_splits=args.inner,shuffle=True,random_state=rep))
                inner_groups=groups[ti] if groups is not None else None
                inner_scores=[]
                for it,iv in inner.split(xt,yt,inner_groups):
                    ia,ib,_=transform_pair(xt.iloc[it],xt.iloc[iv],args.bins,args.continuous)
                    iy=yt[it]
                    ii=(np.arange(ia.shape[1]) if method=='naive' else
                        feature_indices(gain_components(ia,iy),method,args.top_k))
                    ip,_=fit_predict(ia,ib,iy,positive,ii)
                    inner_scores.append(accuracy_score(yt[iv],ip))
                best_accuracy=float(np.mean(inner_scores))
            a,b,names=transform_pair(xt,xv,args.bins,args.continuous)
            if method=='naive':idx=np.arange(a.shape[1])
            else:idx=feature_indices(gain_components(a,yt),method,args.top_k,best_params)
            pred,prob=fit_predict(a,b,yt,positive,idx)
            if groups is not None and np.intersect1d(groups[ti],groups[vi]).size:
                raise RuntimeError('Duplicate group leakage detected')
            negative=next(c for c in classes if c!=positive)
            rows.append(dict(config_signature=signature,repeat=rep,outer_fold=fold,method=method,
                accuracy=accuracy_score(yv,pred),sensitivity=recall_score(yv,pred,pos_label=positive,zero_division=0),
                specificity=recall_score(yv,pred,pos_label=negative,zero_division=0),
                f1=f1_score(yv,pred,pos_label=positive,zero_division=0),
                auc=roc_auc_score((yv==positive).astype(int),prob) if len(np.unique(yv))==2 else np.nan,
                alpha=best_params[0] if best_params else '',beta=best_params[1] if best_params else '',
                gamma=best_params[2] if best_params else '',inner_accuracy=best_accuracy if best_params else '',
                selected_features=json.dumps([names[i] for i in idx],ensure_ascii=False),
                n_train=len(ti),n_test=len(vi),n_selected=len(idx),
                elapsed_seconds=time.perf_counter()-t0))
            print(f'{method}: repeat={rep}, fold={fold+1}/{args.outer}',flush=True)
        # Atomic checkpoint update, so interrupted runs can resume safely.
        new_rows=pd.DataFrame(rows)
        if dest.exists():
            existing=pd.read_csv(dest)
            new_rows=pd.concat([existing,new_rows],ignore_index=True)
        temp=dest.with_suffix('.tmp')
        new_rows.to_csv(temp,index=False)
        os.replace(temp,dest)
        print(f'Checkpoint updated: repeat {rep+1}',flush=True)



# ================================================================
# Dataset-specific notebook settings: edit only this section.
# Each file runs independently with Jupyter %run or Python.
# ================================================================
DATASET_KEY = 'spambase'
METHOD = 'proposed'
DATASET_CONFIG = {'file': 'spambase(1).csv', 'target': 'spam', 'positive': '1', 'exclude': [], 'continuous': ['word_freq_make', 'word_freq_address', 'word_freq_all', 'word_freq_3d', 'word_freq_our', 'word_freq_over', 'word_freq_remove', 'word_freq_internet', 'word_freq_order', 'word_freq_mail', 'word_freq_receive', 'word_freq_will', 'word_freq_people', 'word_freq_report', 'word_freq_addresses', 'word_freq_free', 'word_freq_business', 'word_freq_email', 'word_freq_you', 'word_freq_credit', 'word_freq_your', 'word_freq_font', 'word_freq_000', 'word_freq_money', 'word_freq_hp', 'word_freq_hpl', 'word_freq_george', 'word_freq_650', 'word_freq_lab', 'word_freq_labs', 'word_freq_telnet', 'word_freq_857', 'word_freq_data', 'word_freq_415', 'word_freq_85', 'word_freq_technology', 'word_freq_1999', 'word_freq_parts', 'word_freq_pm', 'word_freq_direct', 'word_freq_cs', 'word_freq_meeting', 'word_freq_original', 'word_freq_project', 'word_freq_re', 'word_freq_edu', 'word_freq_table', 'word_freq_conference', 'char_freq_;', 'char_freq_(', 'char_freq_[', 'char_freq_!', 'char_freq_$', 'char_freq_#', 'capital_run_length_average', 'capital_run_length_longest', 'capital_run_length_total'], 'review_note': 'All 57 predictors are numeric frequencies or run lengths and should be continuous.', 'approved_for_full_run': False, 'group_duplicates': False}

# Place the CSV in the notebook working directory, or edit CSV_PATH.
CSV_PATH = DATASET_CONFIG["file"]
OUTPUT_DIRECTORY = "results_" + METHOD
REPEATS = 100
OUTER_FOLDS = 10
INNER_FOLDS = 10
TOP_K = 10
N_BINS = 5
START_REPEAT = 0
GROUP_IDENTICAL_ROWS = bool(DATASET_CONFIG.get("group_duplicates", False))

# For a quick check BEFORE the full experiment, set:
# REPEATS = 1; OUTER_FOLDS = 2; INNER_FOLDS = 2


def export_excel_and_charts():
    """Export repeat-level means and histograms, like the uploaded original scripts."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from io import BytesIO
    result_dir=Path(OUTPUT_DIRECTORY)
    checkpoint=result_dir/f'{DATASET_KEY}_{METHOD}_checkpoint.csv'
    if not checkpoint.exists():
        print('No checkpoint found. Existing Excel remains unchanged.')
        return
    all_folds=pd.read_csv(checkpoint)
    expected=set(range(START_REPEAT,START_REPEAT+REPEATS))
    counts=all_folds.groupby('repeat').size()
    if not expected.issubset(set(counts.index)) or any(counts.loc[r]!=OUTER_FOLDS for r in expected):
        raise ValueError('Experiment incomplete: checkpoint retained; Excel not finalized.')
    all_folds=all_folds[all_folds['repeat'].isin(expected)].copy()

    metrics=['accuracy','sensitivity','specificity','f1','auc','inner_accuracy']
    repeats=all_folds.groupby('repeat',as_index=False)[metrics].mean()
    for col in metrics:
        repeats['SE '+col]=all_folds.groupby('repeat')[col].sem().to_numpy()
    excel=result_dir/f'{DATASET_KEY}_{METHOD}_nestedCV_results.xlsx'
    with pd.ExcelWriter(excel,engine='xlsxwriter') as writer:
        repeats.to_excel(writer,sheet_name='Metrics',index=False)
        all_folds.to_excel(writer,sheet_name='Outer_Folds',index=False)
        if METHOD != 'naive':
            selected=all_folds[['repeat','outer_fold','selected_features','alpha','beta','gamma']]
            selected.to_excel(writer,sheet_name='Selected_Features',index=False)
        wb=writer.book
        ws=wb.add_worksheet('Histograms')
        for n,col in enumerate(metrics[:5]):
            fig,ax=plt.subplots(figsize=(6,3.2))
            values=repeats[col].dropna().to_numpy(dtype=float)
            bins_count=1 if len(values)<2 or np.ptp(values)<1e-10 else min(20,len(values))
            if len(values): ax.hist(values,bins=bins_count,edgecolor='black')
            ax.set(title=f'{DATASET_KEY} / {METHOD} / {col}',xlabel=col,ylabel='Frequency')
            fig.tight_layout()
            stream=BytesIO();fig.savefig(stream,format='png',dpi=110);plt.close(fig)
            stream.seek(0)
            ws.insert_image(n*18,0,f'{col}.png',{'image_data':stream})
    # The completed run has exactly one result workbook; remove temporary checkpoint.
    checkpoint.unlink()
    print('One Excel workbook saved:',excel)



def main():
    from types import SimpleNamespace
    path=Path(CSV_PATH)
    if not path.exists():
        candidate=Path('data')/path.name
        if candidate.exists(): path=candidate
        else: raise FileNotFoundError(f'CSV missing: {path}. Edit CSV_PATH at the top of this script.')
    df=pd.read_csv(path,low_memory=False)
    target=DATASET_CONFIG['target']
    if target not in df: raise ValueError(f'Missing target column {target} in {path}')
    if df[target].isna().any(): raise ValueError('Target contains missing values')
    positive=next((v for v in pd.unique(df[target]) if str(v)==str(DATASET_CONFIG['positive'])),None)
    if positive is None: raise ValueError(f'Positive class {DATASET_CONFIG["positive"]} not found')
    if set(DATASET_CONFIG['exclude'])-set(df.columns):
        raise ValueError('Excluded columns missing from CSV')
    args=SimpleNamespace(
        csv=str(path),output=str(Path(OUTPUT_DIRECTORY)/f'{DATASET_KEY}_{METHOD}.csv'),
        exclude=list(DATASET_CONFIG['exclude']),continuous=list(DATASET_CONFIG['continuous']),
        group_duplicates=GROUP_IDENTICAL_ROWS,repeats=REPEATS,start_repeat=START_REPEAT,
        outer=OUTER_FOLDS,inner=INNER_FOLDS,top_k=TOP_K,bins=N_BINS)
    print(f'Dataset={DATASET_KEY}, Method={METHOD}, rows={len(df)}, repeats={REPEATS}, outer={OUTER_FOLDS}, inner={INNER_FOLDS}',flush=True)
    run(df,target,positive,METHOD,args)
    export_excel_and_charts()


if __name__ == '__main__':
    main()
