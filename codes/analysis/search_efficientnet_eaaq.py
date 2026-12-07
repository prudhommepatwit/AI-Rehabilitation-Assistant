"""Nested participant-grouped search over cached EfficientNet embeddings and regression models."""
from __future__ import annotations
import argparse,json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import joblib,numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor,HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error,r2_score
from sklearn.model_selection import GroupKFold,cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

def build_candidates(z,hog):
    m=z['embedding_mean']; s=z['embedding_std']; c=z['classes'].reshape(-1,1); temporal=np.concatenate([m,s],axis=1); htemp=np.concatenate([hog['hog_mean'],hog['hog_std'],hog['motion']],axis=1)
    X={'EfficientNet mean':m,'EfficientNet temporal':temporal,'EfficientNet plus class':np.concatenate([temporal,c],axis=1),'EfficientNet plus HOG':np.concatenate([temporal,htemp],axis=1),'EfficientNet HOG class':np.concatenate([temporal,htemp,c],axis=1)}; C=[]
    def add(label,feat,est): C.append((f'{label} [{feat}]',feat,est))
    for feat in X:
        for alpha in (1.0,10.0,100.0): add(f'Ridge alpha={alpha:g}',feat,make_pipeline(StandardScaler(),Ridge(alpha=alpha)))
    for feat in ('EfficientNet mean','EfficientNet temporal','EfficientNet plus class','EfficientNet plus HOG'):
        for cval in (5.0,25.0): add(f'SVR RBF C={cval:g}',feat,make_pipeline(StandardScaler(),SVR(C=cval,epsilon=5.0,gamma='scale')))
    for feat in ('EfficientNet temporal','EfficientNet plus class','EfficientNet plus HOG','EfficientNet HOG class'):
        for leaf in (4,10): add(f'ExtraTrees leaf={leaf}',feat,ExtraTreesRegressor(n_estimators=160,min_samples_leaf=leaf,max_features=.4,n_jobs=1,random_state=2718))
    for feat in ('EfficientNet temporal','EfficientNet plus class','EfficientNet HOG class'):
        add('HistGradientBoosting',feat,HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=11,learning_rate=.05,l2_regularization=1.0,random_state=2718))
    return X,C

def objective(y,p):
    mae=float(mean_absolute_error(y,p)); r2=float(r2_score(y,p)); return mae+10*max(0,.5-r2),mae,r2

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--features',type=Path,default=ROOT / 'codes' / 'models' / 'eaaq_efficientnet_features.npz'); ap.add_argument('--handcrafted',type=Path,default=ROOT / 'codes' / 'models' / 'eaaq_features.npz'); ap.add_argument('--output',type=Path,default=ROOT / 'codes' / 'models'); ap.add_argument('--outer-folds',type=int,default=5); ap.add_argument('--inner-folds',type=int,default=3); a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    z=np.load(a.features,allow_pickle=False); h=np.load(a.handcrafted,allow_pickle=False); X,pool=build_candidates(z,h); y=z['scores'].astype(float); groups=z['groups'].astype(str); names=z['names'].astype(str); oof=np.full(len(y),np.nan); picks=[]; details=[]
    outer=GroupKFold(n_splits=a.outer_folds)
    for fold,(tr,te) in enumerate(outer.split(np.zeros(len(y)),y,groups),1):
        inner=GroupKFold(n_splits=a.inner_folds); rank=[]
        for label,feat,est in pool:
            pred=cross_val_predict(clone(est),X[feat][tr],y[tr],groups=groups[tr],cv=inner,n_jobs=1); obj,mae,r2=objective(y[tr],pred); rank.append((obj,label,feat,est,mae,r2))
        _,label,feat,est,inner_mae,inner_r2=min(rank,key=lambda q:q[0]); est=clone(est).fit(X[feat][tr],y[tr]); p=est.predict(X[feat][te]); oof[te]=p; picks.append(label); details.append({'fold':fold,'participants':sorted(set(groups[te])),'videos':len(te),'candidate':label,'inner_mae':inner_mae,'inner_r2':inner_r2,'outer_mae':float(mean_absolute_error(y[te],p)),'outer_r2':float(r2_score(y[te],p)) if np.var(y[te]) else None}); print(f'Outer fold {fold}/{a.outer_folds}: {label}; MAE {details[-1]["outer_mae"]:.2f}',flush=True)
    mae=float(mean_absolute_error(y,oof)); r2=float(r2_score(y,oof)); by={}
    for label,c in [('E06_wrist_extension',0),('E07_hip_flexion',1)]:
        ix=z['classes']==c; by[label]={'videos':int(ix.sum()),'mae':float(mean_absolute_error(y[ix],oof[ix])),'r2':float(r2_score(y[ix],oof[ix])) if np.var(y[ix]) else None}
    selected=Counter(picks).most_common(1)[0][0]; label,feat,est=next(x for x in pool if x[0]==selected); est.fit(X[feat],y); joblib.dump({'estimator':est,'feature_set':feat,'candidate':label,'encoder':'EfficientNetB0 ImageNet, frozen, avg_pool; three sampled frames/video'},a.output/'eaaq_efficientnet_model.joblib')
    res={'dataset':'MobiPhysio DOI 10.7910/DVN/XSI0QN','evaluation':'nested 5x3 GroupKFold by participant; outer fold not used in candidate selection','videos':len(y),'participants':sorted(set(groups)),'candidate_count':len(pool),'feature_shapes':{k:list(v.shape) for k,v in X.items()},'outer_folds':details,'selected_candidate_by_fold':picks,'selected_for_full_refit':selected,'pooled_nested_oof':{'mae_points':mae,'r2':r2,'by_exercise':by},'acceptance_gate':{'mae_points_max':10.0,'r2_min':.5,'passed':bool(mae<=10 and r2>=.5)}}
    (a.output/'eaaq_efficientnet_search.json').write_text(json.dumps(res,indent=2),encoding='utf-8'); np.savez_compressed(a.output/'eaaq_efficientnet_oof.npz',names=names,groups=groups,scores=y,predictions=oof,classes=z['classes']); print(json.dumps({'selected_candidate_by_fold':picks,'selected_for_full_refit':selected,'pooled_nested_oof':res['pooled_nested_oof'],'acceptance_gate':res['acceptance_gate']},indent=2))
if __name__=='__main__': main()
