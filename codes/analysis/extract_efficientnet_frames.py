"""Save a small set of sampled MobiPhysio frames for a cached EfficientNet feature pass."""
from __future__ import annotations
import argparse, csv, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import cv2
import numpy as np

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=ROOT / 'data' / 'MobiPhysio'); ap.add_argument('--output',type=Path,default=ROOT / 'codes' / 'models' / 'eaaq_rgb_frames.npz'); ap.add_argument('--size',type=int,default=224); ap.add_argument('--frames',type=int,default=3); a=ap.parse_args()
    marks={}; cur=None
    with (a.data/'Physiotherapist Exercise Marking.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.reader(f):
            if row and row[0].strip(): cur=row[0].strip()
            if cur and len(row)>11 and row[11].strip():
                try: marks[cur]=float(row[11])
                except ValueError: pass
    videos=sorted(a.data.glob('E0[67]_P*_*.mp4')); images=[]; names=[]; groups=[]; scores=[]; classes=[]
    for i,v in enumerate(videos,1):
        if v.stem not in marks: continue
        cap=cv2.VideoCapture(str(v)); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); frames=[]
        for p in np.linspace(.15,.85,a.frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES,min(max(n-1,0),int(p*max(n-1,0)))); ok,frame=cap.read()
            if ok: frames.append(cv2.cvtColor(cv2.resize(frame,(a.size,a.size),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB))
        cap.release()
        if len(frames)==a.frames:
            images.append(np.stack(frames)); names.append(v.stem); groups.append(re.search(r'_P(\d+)_',v.stem).group(1)); scores.append(marks[v.stem]); classes.append(int(v.stem.startswith('E07')))
        if i%25==0: print(f'Extracted {i}/{len(videos)}',flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(a.output,images=np.asarray(images,dtype=np.uint8),names=np.asarray(names),groups=np.asarray(groups),scores=np.asarray(scores,dtype=np.float32),classes=np.asarray(classes,dtype=np.int32)); print(f'Saved {len(names)} scored videos and {len(images)*a.frames} RGB frames to {a.output.resolve()}')
if __name__=='__main__': main()
