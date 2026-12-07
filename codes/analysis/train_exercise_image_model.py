"""Train participant-held-out MobiPhysio image classification and score baselines with OpenCV."""
from __future__ import annotations
import argparse, csv, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import cv2
import numpy as np

def participant(name): return re.search(r"_P(\d+)_", name).group(1)

def extract(video: Path, size: int, frames: int):
    cap=cv2.VideoCapture(str(video)); count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if count<1: cap.release(); return []
    hog=cv2.HOGDescriptor((size,size),(16,16),(8,8),(8,8),9); feats=[]; grays=[]
    for p in np.linspace(.15,.85,frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES,min(count-1,int(p*(count-1))))
        ok,frame=cap.read()
        if ok:
            gray=cv2.cvtColor(cv2.resize(frame,(size,size),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
            feats.append(hog.compute(gray).reshape(-1).astype(np.float32)); grays.append(gray)
    cap.release()
    flow=[]
    for before,after in zip(grays,grays[1:]):
        field=cv2.calcOpticalFlowFarneback(before,after,None,.5,2,15,2,5,1.1,0)
        mag=cv2.magnitude(field[:,:,0],field[:,:,1]); flow.extend([float(np.mean(mag)),float(np.std(mag))])
    appearance=np.mean(np.stack(grays).astype(np.float32)/255.0,axis=0).reshape(-1) if grays else np.asarray([],dtype=np.float32)
    return feats,flow,appearance

def metrics(truth,pred):
    cm=[[sum(a==i and b==j for a,b in zip(truth,pred)) for j in (0,1)] for i in (0,1)]
    recalls=[cm[i][i]/max(sum(cm[i]),1) for i in (0,1)]
    precisions=[cm[i][i]/max(cm[0][i]+cm[1][i],1) for i in (0,1)]
    f1=[2*p*r/max(p+r,1e-12) for p,r in zip(precisions,recalls)]
    n=len(truth); correct=sum(a==b for a,b in zip(truth,pred)); p=correct/max(n,1); z=1.96
    den=1+z*z/max(n,1); center=(p+z*z/(2*max(n,1)))/den; half=z*np.sqrt((p*(1-p)+z*z/(4*max(n,1)))/max(n,1))/den
    return {"test_videos":n,"video_accuracy":p,"video_accuracy_95ci_wilson":[float(max(0,center-half)),float(min(1,center+half))],"balanced_accuracy":sum(recalls)/2,"macro_f1":sum(f1)/2,"per_class":{"E06_wrist_extension":{"support":sum(cm[0]),"precision":precisions[0],"recall":recalls[0],"f1":f1[0]},"E07_hip_flexion":{"support":sum(cm[1]),"precision":precisions[1],"recall":recalls[1],"f1":f1[1]}},"confusion_matrix":cm}

def new_svm(kernel):
    m=cv2.ml.SVM_create(); m.setType(cv2.ml.SVM_C_SVC); m.setKernel(kernel); m.setC(1.0)
    if kernel==cv2.ml.SVM_RBF: m.setGamma(.001)
    m.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER+cv2.TERM_CRITERIA_EPS,20000,1e-6)); return m

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=ROOT / 'data' / 'MobiPhysio'); ap.add_argument('--output',type=Path,default=ROOT / 'codes' / 'models'); ap.add_argument('--size',type=int,default=64); ap.add_argument('--frames',type=int,default=3); ap.add_argument('--test-participants',default='05,10,15,20,25,30,35,40,45,50,55,58'); a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    videos=sorted(a.data.glob('E0[67]_P*_*.mp4'))
    if not videos: raise SystemExit('No E06/E07 videos found')
    held=set(a.test_participants.split(',')); dev_ids={'04','09','14','19','24','29','34','39'}; rows=[]
    for i,v in enumerate(videos,1):
        f,flow,appearance=extract(v,a.size,a.frames)
        if f:
            frame_features=np.stack(f); mean=np.mean(frame_features,axis=0)
            temporal=np.concatenate([mean,np.std(frame_features,axis=0),np.asarray(flow,dtype=np.float32)])
            label=int(v.name.startswith('E07')); conditioned=np.concatenate([mean,np.asarray([label],dtype=np.float32)])
            visual=np.concatenate([temporal,appearance])
            rows.append({'path':v,'participant':participant(v.name),'label':label,'frames':frame_features,'feature':mean,'temporal':temporal,'class_conditioned':conditioned,'visual':visual})
        if i%25==0: print(f'Extracted {i}/{len(videos)}',flush=True)
    train=[r for r in rows if r['participant'] not in held and r['participant'] not in dev_ids]; dev=[r for r in rows if r['participant'] in dev_ids]; test=[r for r in rows if r['participant'] in held]
    if not train or not dev or not test: raise SystemExit('Empty train, validation, or test split')
    X=np.vstack([r['frames'] for r in train]).astype(np.float32); Y=np.concatenate([np.full(len(r['frames']),r['label'],np.int32) for r in train]); dev_truth=[r['label'] for r in dev]
    results={'dataset':'MobiPhysio, Harvard Dataverse DOI 10.7910/DVN/XSI0QN','opencv':cv2.__version__,'split':{'train_participants':sorted({r['participant'] for r in train}),'validation_participants':sorted({r['participant'] for r in dev}),'test_participants':sorted({r['participant'] for r in test}),'train_videos':len(train),'validation_videos':len(dev),'test_videos':len(test),'frames_per_video':a.frames,'image_size':a.size},'validation_model_comparison':{}}
    best=(-1,None,None)
    for name,kernel in [('linear_hog',cv2.ml.SVM_LINEAR),('rbf_hog',cv2.ml.SVM_RBF)]:
        m=new_svm(kernel); m.train(X,cv2.ml.ROW_SAMPLE,Y); pred=[]
        for r in dev:
            _,p=m.predict(r['frames']); vals=p.reshape(-1).astype(int); pred.append(int(np.sum(vals)>=len(vals)/2))
        met=metrics(dev_truth,pred); results['validation_model_comparison'][name]=met
        if met['balanced_accuracy']>best[0]: best=(met['balanced_accuracy'],name,m)
    # Compare variants on validation participants only, then refit the chosen model and evaluate the untouched test participants once.
    full_train=train+dev; full_X=np.vstack([r['frames'] for r in full_train]).astype(np.float32); full_Y=np.concatenate([np.full(len(r['frames']),r['label'],np.int32) for r in full_train]); final=new_svm(cv2.ml.SVM_LINEAR if best[1]=='linear_hog' else cv2.ml.SVM_RBF); final.train(full_X,cv2.ml.ROW_SAMPLE,full_Y); final.save(str(a.output/'exercise_hog_svm.xml')); results['selected_model']=best[1]
    test_pred=[]
    for r in test:
        _,p=final.predict(r['frames']); vals=p.reshape(-1).astype(int); test_pred.append(int(np.sum(vals)>=len(vals)/2))
    results['test']=metrics([r['label'] for r in test],test_pred)
    # Scores are the published three-rater EAAQ mean (CSV column 12); rows with a blank video name inherit the previous group.
    marks={}; current=None
    with (a.data/'Physiotherapist Exercise Marking.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.reader(f):
            if row and row[0].strip(): current=row[0].strip()
            if current and len(row)>11 and row[11].strip():
                try: marks[current]=float(row[11])
                except ValueError: pass
    scored=[(r,marks.get(r['path'].stem)) for r in rows]; scored=[(r,s) for r,s in scored if s is not None]; tr=[(r,s) for r,s in scored if r['participant'] not in held]; te=[(r,s) for r,s in scored if r['participant'] in held]
    if len(tr)>=10 and len(te)>=3:
        form_results={}; best_form=(float('inf'),None); train_scored=[(r,s) for r,s in scored if r['participant'] not in held and r['participant'] not in dev_ids]; dev_scored=[(r,s) for r,s in scored if r['participant'] in dev_ids]
        for mode in ('feature','temporal','class_conditioned','visual'):
            reg=cv2.ml.RTrees_create(); reg.setMaxDepth(12); reg.setMinSampleCount(5); reg.setRegressionAccuracy(0.0); reg.setUseSurrogates(False); reg.setMaxCategories(2); reg.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER,300,0))
            reg.train(np.vstack([r[mode] for r,s in train_scored]).astype(np.float32),cv2.ml.ROW_SAMPLE,np.asarray([s for r,s in train_scored],np.float32))
            if dev_scored:
                vd=np.asarray([s for r,s in dev_scored]); vp=np.asarray([reg.predict(r[mode].reshape(1,-1).astype(np.float32))[1][0,0] for r,s in dev_scored]); vmae=float(np.mean(np.abs(vd-vp)))
            else: vmae=float('inf')
            form_results[mode]={'validation_mae_points':vmae,'validation_scored_videos':len(dev_scored)}
            if vmae<best_form[0]: best_form=(vmae,mode)
        mode=best_form[1]; reg=cv2.ml.RTrees_create(); reg.setMaxDepth(12); reg.setMinSampleCount(5); reg.setRegressionAccuracy(0.0); reg.setUseSurrogates(False); reg.setMaxCategories(2); reg.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER,300,0)); reg.train(np.vstack([r[mode] for r,s in tr]).astype(np.float32),cv2.ml.ROW_SAMPLE,np.asarray([s for r,s in tr],np.float32)); yt=np.asarray([s for r,s in te]); yp=np.asarray([reg.predict(r[mode].reshape(1,-1).astype(np.float32))[1][0,0] for r,s in te]); mae=float(np.mean(np.abs(yt-yp))); ss=float(np.sum((yt-yp)**2)); var=float(np.sum((yt-yt.mean())**2)); results['form_score']={'label':'published EAAQ three-rater mean (0-100)','feature_model_comparison':form_results,'selected_features':mode,'train_scored_videos':len(tr),'validation_scored_videos':len(dev_scored),'test_scored_videos':len(te),'mae_points':mae,'r2':float(1-ss/var) if var else None,'interpretation':'research estimate only; not clinician-validated feedback'}; reg.save(str(a.output/'eaaq_score_rtrees.xml'))
    (a.output/'evaluation.json').write_text(json.dumps(results,indent=2),encoding='utf-8'); print(json.dumps(results,indent=2))
if __name__=='__main__': main()
