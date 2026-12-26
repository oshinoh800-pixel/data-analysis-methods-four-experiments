"""Compare longer finite-memory bases without consulting any test forecasts."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='6'
import json,time
import numpy as np
from scipy.linalg import solve
import torch
from explore_models import OUT,load_split,basis
from memory_pipeline import memory_features
from optimize_pipeline import state_predict
torch.set_num_threads(6)
WINDOWS=[2,3,6,16,18,32,36,64,96,120,144,168]
LAGS=[16,18,32,36,64,96,120,144]
D=1265

def long_features(x,stride=1):
    b=basis(x).astype('float32');cs=np.concatenate([np.zeros((len(b),1,30)),b.cumsum(1,dtype='float64')],1);t=np.arange(73,169,stride)
    result=[memory_features(x,stride)]
    for win in WINDOWS:
        low=t-win;v=cs[:,t]-cs[:,np.maximum(low,0)];v+=b[:,:1]*np.maximum(-low,0)[None,:,None]
        result.append((v/win).astype('float32'))
    for lag in LAGS:result.append(b[:,np.maximum(t-1-lag,0)])
    return np.concatenate(result,-1)

def make_features(x,ids,stride):
    result=np.empty((len(ids),len(range(0,96,stride)),D),dtype='float32')
    for start in range(0,len(ids),96):result[start:start+96]=long_features(x[ids[start:start+96]],stride)
    return result.reshape(-1,D)

def main():
    x,y,tr,va,ho=load_split();t0=time.time();ck=torch.load(OUT/'_build/state_dev.pt',weights_only=True,map_location='cpu')
    pt=state_predict(x[tr],ck);pv=np.load(OUT/'_build/state_val.npy');f=make_features(x,tr,4)
    mu=f.mean(0,dtype='float64');sd=f.std(0,dtype='float64');sd[sd<1e-5]=1
    for start in range(0,len(f),10000):f[start:start+10000]=(f[start:start+10000]-mu)/sd
    target=(y[tr]-pt)[:,::4].ravel();ym=float(target.mean());g=np.zeros((D,D));c=np.zeros(D)
    for start in range(0,len(f),10000):
        z=f[start:start+10000].astype('float64');g+=z.T@z;c+=z.T@(target[start:start+10000]-ym)
    del f;fv=make_features(x,va,1)
    for start in range(0,len(fv),10000):fv[start:start+10000]=(fv[start:start+10000]-mu)/sd
    best=float('inf');results=[]
    for alpha in [10,100,1000,10000]:
        coef=solve(g+alpha*np.eye(D),c,assume_a='pos');vp=pv+(fv@coef+ym).reshape(-1,96);score=float(np.abs(vp-y[va]).mean());row={'alpha':alpha,'validation_mae':score};results.append(row);print(row,flush=True)
        if score<best:
            best=score;np.savez(OUT/'_build/long_ridge.npz',mean=mu,std=sd,coef=coef,intercept=ym,alpha=alpha);np.save(OUT/'_build/long_val.npy',vp)
    (OUT/'_build/long_memory_results.json').write_text(json.dumps({'features':D,'results':results,'seconds':time.time()-t0},indent=2),encoding='utf8')
if __name__=='__main__':main()
