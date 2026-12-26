"""Training-only exploration; never reads test_x.npy."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='6'
import json, time, pathlib
import numpy as np
from scipy.signal import lfilter
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

ROOT=pathlib.Path(__file__).resolve().parents[1]
OUT=pathlib.Path(__file__).resolve().parent
OUT.joinpath('_build').mkdir(exist_ok=True)
def load_split():
    x=np.load(ROOT/'学生包/train_x.npy')
    y=np.load(ROOT/'学生包/train_y.npy')
    ids=np.random.default_rng(20261226).permutation(len(x))
    return x,y,ids[:9571],ids[9571:11622],ids[11622:]
def mode_state(x):
    commands=x[:,:,4]
    idx=np.maximum.accumulate(np.where(commands!=0,np.arange(168)[None,:],0),axis=1)
    return np.take_along_axis(commands,idx,axis=1)
def basis(x):
    a=x[:,:,[0,1,2,3,5]].astype('float64')
    m=mode_state(x)[...,None]
    v=np.concatenate([a,m,a*a,a*a*a,np.tanh(a),a*m,
        (a[:,:,0]*a[:,:,1])[...,None],(a[:,:,0]*a[:,:,2])[...,None],
        (a[:,:,0]*a[:,:,4])[...,None],np.ones_like(m)],axis=2)
    return v
def features(x,kind='thermal',stride=1):
    v=basis(x)
    if kind=='local':return v[:,72::stride,:].astype('float32')
    ff=[]
    for decay in [0.,0.5,0.8,0.9,0.95,0.975,0.99,0.995]:
        z=lfilter([1-decay],[1,-decay],v,axis=1)
        ff.append(z[:,72::stride,:].astype('float32'))
    # Initial conditions are per sample; no cross-sample information.
    t=np.arange(73,169,stride)[None,:,None]
    for decay in [0.8,0.95,0.975,0.99,0.995]:
        ff.append((v[:,0:1,[0,1,2,3,4,5,29]]*decay**t).astype('float32'))
    return np.concatenate(ff,axis=2).astype('float32')
def main():
    x,y,tr,va,ho=load_split()
    np.savez(OUT/'_build/split.npz',train=tr,validation=va,holdout=ho)
    print('mean baseline',mean_absolute_error(y[va],np.broadcast_to(y[tr].mean(0),y[va].shape)),flush=True)
    results=[]
    for kind in ['local','thermal']:
        st=time.time()
        ft=features(x[tr],kind,stride=4).reshape(-1,30 if kind=='local' else 275)
        yt=y[tr,::4].ravel()
        fv=features(x[va],kind).reshape(len(va)*96,-1)
        mean=ft.mean(0);std=ft.std(0);std[std<1e-5]=1
        ft=(ft-mean)/std; fv=(fv-mean)/std
        for alpha in [.001,1,100]:
            model=Ridge(alpha=alpha).fit(ft,yt)
            pred=model.predict(fv).reshape(len(va),96)
            score=float(mean_absolute_error(y[va],pred))
            print(kind,alpha,'MAE',score,'time',time.time()-st,flush=True)
            results.append({'kind':kind,'alpha':alpha,'validation_mae':score})
        del ft,fv
    (OUT/'_build/exploration_results.json').write_text(json.dumps(results,indent=2),encoding='utf8')
if __name__=='__main__':main()
