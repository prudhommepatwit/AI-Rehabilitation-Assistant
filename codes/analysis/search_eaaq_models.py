"""Nested participant-grouped model search for MobiPhysio EAAQ scores."""
from __future__ import annotations
import argparse, json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.linear_model import Ridge

def get_features(z):
    h=z['hog_mean']; s=z['hog_std']; flow=z['motion']; pix=z['pixels']; cls=z['classes'].reshape(-1,1); view=z['view']
    temporal=np.concatenate([h,s,flow],axis=1)
    return {'hog':h,'temporal':temporal,'visual':np.concatenate([temporal,pix],axis=1),'class_hog':np.concatenate([h,cls],axis=1),'class_temporal':np.concatenate([temporal,cls],axis=1),'metadata_temporal':np.concatenate([temporal,cls,view],axis=1)}

def candidates():
    out=[]
    for feat in ('hog','temporal','visual','class_hog','class_temporal'):
        for alpha in (1.0,10.0,100.0):
            out.append((f'Ridge alpha={alpha:g} [{feat}]',feat,make_pipeline(StandardScaler(),Ridge(alpha=alpha))))
    for feat in ('hog','temporal','class_temporal'):
        for c in (10.0,50.0):
            out.append((f'SVR RBF C={c:g} [{feat}]',feat,make_pipeline(StandardScaler(),SVR(C=c,epsilon=5.0,gamma='scale'))))
    for feat in ('temporal','visual','class_temporal'):
        for leaf in (3,8):
            out.append((f'ExtraTrees leaf={leaf} [{feat}]',feat,ExtraTreesRegressor(n_estimators=160,min_samples_leaf=leaf,max_features=0.35,n_jobs=-1,random_state=2718)))
    for feat in ('temporal','class_temporal'):
        for frac in (0.2,0.5):
            out.append((f'RandomForest max_features={frac:g} [{feat}]',feat,RandomForestRegressor(n_estimators=180,min_samples_leaf=4,max_features=frac,n_jobs=-1,random_state=2718)))
    for feat in ('hog','temporal','class_temporal'):
        for leaves in (7,15):
            out.append((f'HistGradientBoosting leaves={leaves} [{feat}]',feat,HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=leaves,learning_rate=0.05,l2_regularization=1.0,random_state=2718)))
    for feat in ('hog','class_temporal'):
        for k in (5,11):
            out.append((f'KNN k={k} [{feat}]',feat,make_pipeline(StandardScaler(),KNeighborsRegressor(n_neighbors=k,weights='distance',p=2))))
    return out

def objective(y,p):
    mae=float(mean_absolute_error(y,p)); r2=float(r2_score(y,p))
    return mae+10*max(0.0,0.50-r2),mae,r2

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--features',type=Path,default=ROOT / 'codes' / 'models' / 'eaaq_features.npz'); ap.add_argument('--output',type=Path,default=ROOT / 'codes' / 'models'); ap.add_argument('--outer-folds',type=int,default=5); ap.add_argument('--inner-folds',type=int,default=3); a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    z=np.load(a.features,allow_pickle=False); feature_sets=get_features(z); y=z['scores'].astype(float); groups=z['groups'].astype(str); names=z['names'].astype(str); pool=candidates(); outer=GroupKFold(n_splits=a.outer_folds); oof=np.full(len(y),np.nan); chosen=[]; fold_details=[]; inner_summary={c[0]:[] for c in pool}
    for fold,(train_idx,test_idx) in enumerate(outer.split(np.zeros(len(y)),y,groups),1):
        inner=GroupKFold(n_splits=a.inner_folds); ranked=[]
        for name,feat,est in pool:
            pred=cross_val_predict(clone(est),feature_sets[feat][train_idx],y[train_idx],groups=groups[train_idx],cv=inner,n_jobs=1)
            obj,mae,r2=objective(y[train_idx],pred); ranked.append((obj,name,feat,est,mae,r2)); inner_summary[name].append({'outer_fold':fold,'inner_mae':mae,'inner_r2':r2})
        _,name,feat,est,inner_mae,inner_r2=min(ranked,key=lambda x:x[0]); est=clone(est); est.fit(feature_sets[feat][train_idx],y[train_idx]); p=est.predict(feature_sets[feat][test_idx]); oof[test_idx]=p; chosen.append(name)
        fold_details.append({'fold':fold,'test_participants':sorted(set(groups[test_idx])),'test_videos':int(len(test_idx)),'selected_candidate':name,'inner_mae':inner_mae,'inner_r2':inner_r2,'outer_mae':float(mean_absolute_error(y[test_idx],p)),'outer_r2':float(r2_score(y[test_idx],p)) if np.var(y[test_idx]) else None})
        print(f'Outer fold {fold}/{a.outer_folds}: {name}; outer MAE {fold_details[-1]["outer_mae"]:.2f}',flush=True)
    if np.isnan(oof).any(): raise RuntimeError('Some videos did not receive out-of-fold predictions')
    mae=float(mean_absolute_error(y,oof)); r2=float(r2_score(y,oof)); class_errors={}
    for label,name in [(0,'E06_wrist_extension'),(1,'E07_hip_flexion')]:
        ix=z['classes']==label; class_errors[name]={'videos':int(ix.sum()),'mae':float(mean_absolute_error(y[ix],oof[ix])),'r2':float(r2_score(y[ix],oof[ix])) if np.var(y[ix]) else None}
    selected=Counter(chosen).most_common(1)[0][0]; fit_candidate=next(c for c in pool if c[0]==selected); _,feat,est=fit_candidate; est.fit(feature_sets[feat],y); joblib.dump({'estimator':est,'feature_set':feat,'candidate':selected,'feature_version':'eaaq_features_v1'},a.output/'eaaq_model_search.joblib')
    baseline=np.full_like(y,np.nan); baseline_splits=GroupKFold(n_splits=a.outer_folds)
    for tr,te in baseline_splits.split(np.zeros(len(y)),y,groups): baseline[te]=np.mean(y[tr])
    result={'dataset':'MobiPhysio DOI 10.7910/DVN/XSI0QN','evaluation':'nested group cross-validation with participants assigned wholly to folds; five outer folds, three inner folds; model selection uses training participants only','videos':len(y),'participants':sorted(set(groups)),'feature_shapes':{k:list(v.shape) for k,v in feature_sets.items()},'candidate_count':len(pool),'outer_fold_results':fold_details,'selected_candidate_by_fold':chosen,'selected_for_full_refit':selected,'pooled_nested_oof':{'mae_points':mae,'r2':r2,'baseline_mean_mae':float(mean_absolute_error(y,baseline)),'baseline_mean_r2':float(r2_score(y,baseline)),'by_exercise':class_errors},'acceptance_gate':{'mae_points_max':10.0,'r2_min':0.5,'passed':bool(mae<=10 and r2>=0.5)},'inner_search':inner_summary}
    (a.output/'eaaq_model_search.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); np.savez_compressed(a.output/'eaaq_oof_predictions.npz',names=names,groups=groups,scores=y,predictions=oof,classes=z['classes']); print(json.dumps({'selected_candidate_by_fold':chosen,'selected_for_full_refit':selected,'pooled_nested_oof':result['pooled_nested_oof'],'acceptance_gate':result['acceptance_gate']},indent=2))
if __name__=='__main__': main()
