"""Training/validation-only diagnostic for finite-window memory."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='3'
import json,time
import numpy as np
from scipy.signal import lfilter
from scipy.linalg import solve
import torch
from explore_models import OUT,load_split,basis
from optimize_pipeline import state_predict
torch.set_num_threads(3)

def memory_features(x,stride=4):
    b=basis(x).astype('float32');f=[]
    for window in [4,8,12,24,48,72]:
        f.append(lfilter(np.ones(window)/window,[1.],b,axis=1)[:,72::stride].astype('float32'))
    for lag in [1,4,8,12,24,48,72]:f.append(b[:,72-lag:168-lag:stride])
    return np.concatenate(f,-1)

def main():
    x,y,tr,va,ho=load_split();ck=torch.load(OUT/'_build/state_dev.pt',weights_only=True,map_location='cpu');t0=time.time()
    pt=state_predict(x[tr],ck);pv=np.load(OUT/'_build/state_val.npy');d=390
    f=memory_features(x[tr]).reshape(-1,d);mu=f.mean(0,dtype='float64');sd=f.std(0,dtype='float64');sd[sd<1e-6]=1;f=((f-mu)/sd).astype('float32')
    target=(y[tr]-pt)[:,::4].ravel().astype('float64');ym=target.mean();gram=np.zeros((d,d));cross=np.zeros(d)
    for start in range(0,len(f),10000):
        z=f[start:start+10000].astype('float64');gram+=z.T@z;cross+=z.T@(target[start:start+10000]-ym)
    del f
    fv=((memory_features(x[va],1).reshape(-1,d)-mu)/sd).astype('float32');results=[]
    for alpha in [1,100,10000]:
        coef=solve(gram+alpha*np.eye(d),cross,assume_a='pos');pred=pv+(fv@coef+ym).reshape(-1,96)
        r={'alpha':alpha,'validation_mae':float(np.abs(pred-y[va]).mean())};results.append(r);print(r,flush=True)
    (OUT/'_build/memory_probe.json').write_text(json.dumps({'results':results,'seconds':time.time()-t0},indent=2),encoding='utf8')
if __name__=='__main__':main()
