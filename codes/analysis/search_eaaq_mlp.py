"""Nested participant-grouped neural-regressor search on cached visual embeddings."""
from __future__ import annotations
import argparse,json,warnings
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import joblib,numpy as np
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error,r2_score
from sklearn.model_selection import GroupKFold,cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def main():
    warnings.filterwarnings('ignore',category=ConvergenceWarning)
    ap=argparse.ArgumentParser(); ap.add_argument('--features',type=Path,default=ROOT / 'codes' / 'models' / 'eaaq_efficientnet_features.npz'); ap.add_argument('--handcrafted',type=Path,default=ROOT / 'codes' / 'models' / 'eaaq_features.npz'); ap.add_argument('--output',type=Path,default=ROOT / 'codes' / 'models'); ap.add_argument('--outer-folds',type=int,default=5); ap.add_argument('--inner-folds',type=int,default=3); a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    z=np.load(a.features,allow_pickle=False); h=np.load(a.handcrafted,allow_pickle=False); mean=z['embedding_mean']; std=z['embedding_std']; cls=z['classes'].reshape(-1,1); ht=np.concatenate([h['hog_mean'],h['hog_std'],h['motion']],axis=1)
    X={'cnn_class':np.concatenate([mean,cls],axis=1),'cnn_temporal_class':np.concatenate([mean,std,cls],axis=1),'cnn_hog_class':np.concatenate([mean,std,ht,cls],axis=1)}; y=z['scores'].astype(float); groups=z['groups'].astype(str); names=z['names'].astype(str); candidates=[]
    for feat in X:
        for hidden,alpha in [((32,),10.0),((64,),10.0),((64,16),100.0)]:
            estimator=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=hidden,alpha=alpha,learning_rate_init=.0005,max_iter=400,tol=1e-4,early_stopping=False,random_state=2718))
            candidates.append((f'MLP{hidden} alpha={alpha:g} [{feat}]',feat,estimator))
    outer=GroupKFold(n_splits=a.outer_folds); oof=np.full(len(y),np.nan); picks=[]; details=[]
    for fold,(tr,te) in enumerate(outer.split(np.zeros(len(y)),y,groups),1):
        inner=GroupKFold(n_splits=a.inner_folds); rank=[]
        for name,feat,est in candidates:
            pred=cross_val_predict(clone(est),X[feat][tr],y[tr],groups=groups[tr],cv=inner,n_jobs=1); mae=float(mean_absolute_error(y[tr],pred)); r2=float(r2_score(y[tr],pred)); objective=mae+10*max(0,.5-r2); rank.append((objective,name,feat,est,mae,r2))
        _,name,feat,est,im,ir=min(rank,key=lambda q:q[0]); est=clone(est).fit(X[feat][tr],y[tr]); p=est.predict(X[feat][te]); oof[te]=p; picks.append(name); details.append({'fold':fold,'participants':sorted(set(groups[te])),'videos':len(te),'candidate':name,'inner_mae':im,'inner_r2':ir,'outer_mae':float(mean_absolute_error(y[te],p)),'outer_r2':float(r2_score(y[te],p)) if np.var(y[te]) else None}); print(f'Outer fold {fold}/{a.outer_folds}: {name}; MAE {details[-1]["outer_mae"]:.2f}',flush=True)
    mae=float(mean_absolute_error(y,oof)); r2=float(r2_score(y,oof)); selected=Counter(picks).most_common(1)[0][0]; _,feat,est=next(c for c in candidates if c[0]==selected); est.fit(X[feat],y); joblib.dump({'estimator':est,'feature_set':feat,'candidate':selected,'encoder':'EfficientNetB0 ImageNet, frozen, avg_pool; three sampled frames/video'},a.output/'eaaq_mlp_model.joblib'); by={}
    for label,cl in [('E06_wrist_extension',0),('E07_hip_flexion',1)]:
        ix=z['classes']==cl; by[label]={'videos':int(ix.sum()),'mae':float(mean_absolute_error(y[ix],oof[ix])),'r2':float(r2_score(y[ix],oof[ix])) if np.var(y[ix]) else None}
    res={'dataset':'MobiPhysio DOI 10.7910/DVN/XSI0QN','evaluation':'nested 5x3 GroupKFold by participant; outer fold not used in candidate selection','videos':len(y),'participants':sorted(set(groups)),'outer_folds':details,'selected_candidate_by_fold':picks,'selected_for_full_refit':selected,'pooled_nested_oof':{'mae_points':mae,'r2':r2,'by_exercise':by},'acceptance_gate':{'mae_points_max':10.0,'r2_min':.5,'passed':bool(mae<=10 and r2>=.5)}}
    (a.output/'eaaq_mlp_search.json').write_text(json.dumps(res,indent=2),encoding='utf-8'); np.savez_compressed(a.output/'eaaq_mlp_oof.npz',names=names,groups=groups,scores=y,predictions=oof,classes=z['classes']); print(json.dumps({'selected_candidate_by_fold':picks,'selected_for_full_refit':selected,'pooled_nested_oof':res['pooled_nested_oof'],'acceptance_gate':res['acceptance_gate']},indent=2))
if __name__=='__main__': main()
