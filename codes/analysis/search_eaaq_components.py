"""Nested participant-grouped regressors for the seven EAAQ rubric components."""
from __future__ import annotations
import argparse,csv,json
from collections import Counter,defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import joblib,numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor,HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error,r2_score
from sklearn.model_selection import GroupKFold,cross_val_predict
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

def component_labels(path):
    entries=defaultdict(list); current=None
    with path.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.reader(f):
            if row and row[0].strip(): current=row[0].strip()
            if not current or len(row)<9: continue
            try: v=np.asarray([float(x) for x in row[2:9]],dtype=np.float32)
            except ValueError: continue
            entries[current].append(v)
    return {k:np.mean(v,axis=0) for k,v in entries.items() if v}

def objective(y,p):
    mae=float(mean_absolute_error(y,p)); r2=float(r2_score(y,p)); return mae+10*max(0,.5-r2),mae,r2

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--features',type=Path,default=ROOT / 'codes' / 'models' / 'eaaq_features.npz'); ap.add_argument('--efficientnet',type=Path,default=ROOT / 'codes' / 'models' / 'eaaq_efficientnet_features.npz'); ap.add_argument('--marking-csv',type=Path,default=ROOT / 'data' / 'MobiPhysio' / 'Physiotherapist Exercise Marking.csv'); ap.add_argument('--output',type=Path,default=ROOT / 'codes' / 'models'); ap.add_argument('--outer-folds',type=int,default=5); ap.add_argument('--inner-folds',type=int,default=3); a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    z=np.load(a.features,allow_pickle=False); ez=np.load(a.efficientnet,allow_pickle=False); comps=component_labels(a.marking_csv); names=z['names'].astype(str); keep=[i for i,n in enumerate(names) if n in comps]; names=names[keep]; ycomp=np.stack([comps[n] for n in names]); y=(ycomp.sum(axis=1)/7*100).astype(float); groups=z['groups'][keep].astype(str); classes=z['classes'][keep].reshape(-1,1); h=np.concatenate([z['hog_mean'][keep],z['hog_std'][keep],z['motion'][keep]],axis=1); e=ez['embedding_mean']; ep=ez['embedding_std']; ex={'hog':h,'effnet':np.concatenate([e,ep],axis=1),'fused':np.concatenate([h,e,ep,classes],axis=1)}
    if len(y)!=len(z['scores'][keep]) or np.max(np.abs(y-z['scores'][keep]))>0.02: raise ValueError('Averaged component labels do not reproduce CSV EAAQ mean score')
    candidates=[]
    def add(name,feat,model): candidates.append((f'{name} [{feat}]',feat,model))
    for feat in ex:
        for alpha in (1.0,50.0): add(f'Ridge alpha={alpha:g}',feat,make_pipeline(StandardScaler(),Ridge(alpha=alpha)))
    for feat in ('hog','effnet','fused'):
        for leaf in (3,8): add(f'ExtraTrees leaf={leaf}',feat,ExtraTreesRegressor(n_estimators=140,min_samples_leaf=leaf,max_features=.35,n_jobs=1,random_state=2718))
    for feat in ('hog','fused'):
        add('RandomForest leaf=5',feat,RandomForestRegressor(n_estimators=140,min_samples_leaf=5,max_features=.25,n_jobs=1,random_state=2718))
    for feat in ('hog','effnet','fused'):
        add('MultiOutput SVR C=5',feat,make_pipeline(StandardScaler(),MultiOutputRegressor(SVR(C=5,epsilon=.08,gamma='scale'),n_jobs=1)))
    outer=GroupKFold(n_splits=a.outer_folds); oof=np.full(len(y),np.nan); coof=np.full_like(ycomp,np.nan); picks=[]; details=[]
    def score_parts(ytrue,parts):
        final=np.clip(parts,0,1).sum(axis=1)/7*100
        return objective(ytrue,final),final
    for fold,(tr,te) in enumerate(outer.split(np.zeros(len(y)),y,groups),1):
        inner=GroupKFold(n_splits=a.inner_folds); ranked=[]
        for name,feat,est in candidates:
            pp=cross_val_predict(clone(est),ex[feat][tr],ycomp[tr],groups=groups[tr],cv=inner,n_jobs=1); (obj,mae,r2),_ = score_parts(y[tr],pp); ranked.append((obj,name,feat,est,mae,r2))
        _,name,feat,est,im,ir=min(ranked,key=lambda v:v[0]); est=clone(est).fit(ex[feat][tr],ycomp[tr]); pred=est.predict(ex[feat][te]); (obj,mae,r2),final=score_parts(y[te],pred); oof[te]=final; coof[te]=np.clip(pred,0,1); picks.append(name); details.append({'fold':fold,'participants':sorted(set(groups[te])),'videos':len(te),'candidate':name,'inner_mae':im,'inner_r2':ir,'outer_mae':mae,'outer_r2':r2}); print(f'Outer fold {fold}/{a.outer_folds}: {name}; MAE {mae:.2f}',flush=True)
    mae=float(mean_absolute_error(y,oof)); r2=float(r2_score(y,oof)); selected=Counter(picks).most_common(1)[0][0]; _,feat,est=next(c for c in candidates if c[0]==selected); est.fit(ex[feat],ycomp); joblib.dump({'estimator':est,'feature_set':feat,'candidate':selected,'target_components':['primary_1','primary_2','primary_3','primary_4','control_1','control_2','control_3'],'score_conversion':'clip each predicted factor to [0,1], sum / 7 * 100'},a.output/'eaaq_components_model.joblib'); by={}
    for label,cl in [('E06_wrist_extension',0),('E07_hip_flexion',1)]:
        ix=z['classes'][keep]==cl; by[label]={'videos':int(ix.sum()),'mae':float(mean_absolute_error(y[ix],oof[ix])),'r2':float(r2_score(y[ix],oof[ix])) if np.var(y[ix]) else None}
    res={'dataset':'MobiPhysio DOI 10.7910/DVN/XSI0QN','evaluation':'nested 5x3 GroupKFold by participant; separate regression for seven averaged rater factors, sum transformed back to 0-100','videos':len(y),'participants':sorted(set(groups)),'outer_folds':details,'selected_candidate_by_fold':picks,'selected_for_full_refit':selected,'pooled_nested_oof':{'mae_points':mae,'r2':r2,'by_exercise':by},'acceptance_gate':{'mae_points_max':10,'r2_min':.5,'passed':bool(mae<=10 and r2>=.5)}}
    (a.output/'eaaq_components_search.json').write_text(json.dumps(res,indent=2),encoding='utf-8'); np.savez_compressed(a.output/'eaaq_components_oof.npz',names=names,groups=groups,scores=y,predictions=oof,components=ycomp,component_predictions=coof,classes=z['classes'][keep]); print(json.dumps({'selected_candidate_by_fold':picks,'selected_for_full_refit':selected,'pooled_nested_oof':res['pooled_nested_oof'],'acceptance_gate':res['acceptance_gate']},indent=2))
if __name__=='__main__': main()
