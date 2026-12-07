"""Extract compact visual features for grouped cross-validation of MobiPhysio EAAQ scores."""
from __future__ import annotations
import argparse, csv, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import cv2
import numpy as np

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=ROOT / 'data' / 'MobiPhysio'); ap.add_argument('--output',type=Path,default=ROOT / 'codes' / 'models' / 'eaaq_features.npz'); ap.add_argument('--size',type=int,default=64); ap.add_argument('--frames',type=int,default=5); a=ap.parse_args()
    marks={}; current=None
    with (a.data/'Physiotherapist Exercise Marking.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.reader(f):
            if row and row[0].strip(): current=row[0].strip()
            if current and len(row)>11 and row[11].strip():
                try: marks[current]=float(row[11])
                except ValueError: pass
    videos=sorted(a.data.glob('E0[67]_P*_*.mp4')); hog=cv2.HOGDescriptor((a.size,a.size),(16,16),(8,8),(8,8),9)
    names=[]; groups=[]; scores=[]; classes=[]; means=[]; stds=[]; pixels=[]; motion=[]; meta=[]
    for i,v in enumerate(videos,1):
        if v.stem not in marks: continue
        cap=cv2.VideoCapture(str(v)); count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); grays=[]; hf=[]
        for pos in np.linspace(.12,.88,a.frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES,min(max(count-1,0),int(pos*max(count-1,0)))); ok,frame=cap.read()
            if ok:
                gray=cv2.cvtColor(cv2.resize(frame,(a.size,a.size),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY); grays.append(gray); hf.append(hog.compute(gray).reshape(-1).astype(np.float32))
        cap.release()
        if not hf: continue
        hf=np.stack(hf); mean=hf.mean(axis=0); std=hf.std(axis=0); gray_stack=np.stack(grays).astype(np.float32)/255.0
        flow=[]
        for before,after in zip(grays,grays[1:]):
            field=cv2.calcOpticalFlowFarneback(before,after,None,.5,2,15,2,5,1.1,0); mag=cv2.magnitude(field[:,:,0],field[:,:,1]); flow.extend([float(mag.mean()),float(mag.std())])
        names.append(v.stem); groups.append(re.search(r'_P(\d+)_',v.stem).group(1)); scores.append(marks[v.stem]); classes.append(int(v.stem.startswith('E07'))); means.append(mean); stds.append(std); pixels.append(cv2.resize(gray_stack.mean(axis=0),(32,32),interpolation=cv2.INTER_AREA).reshape(-1)); motion.append(flow); meta.append([int('_AF_' in v.stem),int('_AL_' in v.stem),int('_AR_' in v.stem)])
        if i%25==0: print(f'Extracted {i}/{len(videos)}',flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,names=np.asarray(names),groups=np.asarray(groups),scores=np.asarray(scores,dtype=np.float32),classes=np.asarray(classes,dtype=np.int32),hog_mean=np.stack(means),hog_std=np.stack(stds),pixels=np.stack(pixels),motion=np.asarray(motion,dtype=np.float32),view=np.asarray(meta,dtype=np.float32))
    print(json.dumps({'videos':len(names),'scored':len(scores),'participants':sorted(set(groups)),'output':str(a.output.resolve()),'opencv':cv2.__version__},indent=2))
if __name__=='__main__': main()
