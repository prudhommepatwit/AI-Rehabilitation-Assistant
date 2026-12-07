"""Use the locally cached ImageNet EfficientNetB0 weights to embed sampled video frames."""
from __future__ import annotations
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import numpy as np

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--frames',type=Path,default=ROOT / 'codes' / 'models' / 'eaaq_rgb_frames.npz'); ap.add_argument('--weights',type=Path,default=Path.home()/'.keras/models/efficientnetb0.h5'); ap.add_argument('--output',type=Path,default=ROOT / 'codes' / 'models' / 'eaaq_efficientnet_features.npz'); ap.add_argument('--batch-size',type=int,default=16); a=ap.parse_args()
    import tensorflow as tf
    from tensorflow.keras.applications import EfficientNetB0
    z=np.load(a.frames,allow_pickle=False); images=z['images']; n,frame_count,h,w,c=images.shape
    base=EfficientNetB0(weights=None,include_top=True); base.load_weights(str(a.weights)); encoder=tf.keras.Model(inputs=base.input,outputs=base.get_layer('avg_pool').output)
    x=images.reshape(n*frame_count,h,w,c).astype(np.float32); vectors=encoder.predict(x,batch_size=a.batch_size,verbose=1); vectors=vectors.reshape(n,frame_count,-1)
    a.output.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(a.output,embedding_mean=vectors.mean(axis=1),embedding_std=vectors.std(axis=1),names=z['names'],groups=z['groups'],scores=z['scores'],classes=z['classes']); print(f'Saved {n} video embeddings with {vectors.shape[-1]} dimensions to {a.output.resolve()}')
if __name__=='__main__': main()
