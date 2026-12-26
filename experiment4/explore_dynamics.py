"""Fit one-step dynamics on labeled training records; validate free rollouts.
Training previous targets are predictors for estimating the transition law.
At inference every state is initialized from a training scalar and updated
using plans and its own predictions, with zero access to observed oil temps.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='4'
import json
import numpy as np
from scipy.linalg import solve
from explore_models import OUT,load_split,basis
def main():
    x,y,tr,va,ho=load_split();mean=float(y[tr].mean());s=8.
    phi=basis(x[tr]);vphi=basis(x[va]);res=[]
    for mode in ['constant','cooling','all']:
        # Predict centered temperature. Current and previous plan bases allow
        # direct temperature offsets alongside slower internal heat dynamics.
        b=np.concatenate([phi[:,73:,:],phi[:,72:-1,:]],axis=2).reshape(-1,60)
        a=phi[:,73:,[1,16]] if mode=='cooling' else (phi[:,73:,:] if mode=='all' else phi[:,73:,29:30])
        if mode=='cooling':a=np.concatenate([a,np.ones_like(a[:,:,:1])],axis=-1)
        af=a.reshape(-1,a.shape[-1]);prev=((y[tr,:-1]-mean)/s).reshape(-1,1)
        f=np.concatenate([b,af*prev],axis=-1);target=((y[tr,1:]-mean)/s).ravel()
        mu=f.mean(0);sd=f.std(0);sd[sd<1e-7]=1;z=(f-mu)/sd
        coef=solve(z.T@z+np.eye(z.shape[1])*.1,z.T@target,assume_a='pos');coef=coef/sd;intercept=-float(mu@coef)
        vb=np.concatenate([vphi,np.concatenate([vphi[:,:1],vphi[:,:-1]],axis=1)],axis=-1)
        aa=vphi[:,:,[1,16]] if mode=='cooling' else (vphi if mode=='all' else vphi[:,:,29:30])
        if mode=='cooling':aa=np.concatenate([aa,np.ones_like(aa[:,:,:1])],axis=-1)
        ar=aa@coef[60:];forcing=vb@coef[:60]+intercept
        for clip in [(0.,.999),(.5,.999),(0.,1.1)]:
            decay=np.clip(ar,*clip);state=np.zeros(len(va));pred=[]
            for j in range(168):
                state=decay[:,j]*state+forcing[:,j]
                if j>=72:pred.append(state*s+mean)
            pred=np.stack(pred,axis=1);score=float(np.abs(pred-y[va]).mean())
            row={'mode':mode,'clip':clip,'validation_mae':score,'ar_quantiles':np.quantile(ar,[0,.01,.5,.99,1]).tolist()};res.append(row);print(row,flush=True)
            np.savez(OUT/f'_build/arx_{mode}_{clip[0]}_{clip[1]}.npz',coef=coef,intercept=intercept,center=mean,scale=s,clip=clip)
        del b,a,af,prev,f,z
    (OUT/'_build/arx_results.json').write_text(json.dumps(res,indent=2),encoding='utf8')
if __name__=='__main__':main()
