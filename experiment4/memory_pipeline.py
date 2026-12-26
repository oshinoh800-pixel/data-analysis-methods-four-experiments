"""Finite-window and exponential memory residuals, supervised by train_y only.
Run --develop, then finalize_refinement.py, or --refit after frozen selection.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='3'
import argparse,time,json
import numpy as np
import torch
from torch import nn
from scipy.linalg import solve
from explore_models import OUT,ROOT,load_split,basis,features
from optimize_pipeline import state_predict
from train_residual import predict_net
torch.set_num_threads(3)
DEST=OUT/'models_memory';DEST.mkdir(exist_ok=True)
D=665

def memory_features(x,stride=1):
    b=basis(x).astype('float32');cs=np.concatenate([np.zeros((len(b),1,30)),np.cumsum(b,axis=1,dtype='float64')],axis=1);f=[]
    t=np.arange(73,169,stride)
    for win in [4,8,12,24,48,72]:f.append(((cs[:,t]-cs[:,t-win])/win).astype('float32'))
    for lag in [1,4,8,12,24,48,72]:f.append(b[:,72-lag:168-lag:stride])
    f.append(features(x,stride=stride));return np.concatenate(f,-1)

class MemoryNet(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(D,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):return self.net(x).squeeze(-1)

def make_features(x,ids,stride):
    out=np.empty((len(ids),len(range(0,96,stride)),D),dtype='float32')
    for start in range(0,len(ids),128):out[start:start+128]=memory_features(x[ids[start:start+128]],stride)
    return out.reshape(-1,D)

def predict(x,pars,net,baseck):
    result=[];net.eval()
    for start in range(0,len(x),128):
        z=x[start:start+128];f=((memory_features(z).reshape(-1,D)-pars['mean'])/pars['std']).astype('float32')
        correction=(f@pars['coef']+pars['intercept']).astype('float32')+predict_net(net,f)
        result.append(state_predict(z,baseck)+correction.reshape(-1,96))
    return np.concatenate(result)

def train(refit=False,epochs=90):
    x,y,tr,va,ho=load_split();ids=np.arange(len(x)) if refit else tr;tag='memory_full' if refit else 'memory'
    if refit:
        cfg=json.loads((OUT/'最终实验指标.json').read_text(encoding='utf8'));epochs=cfg['memory_full_epochs']
        baseck=torch.load(OUT/'models_optimized/state_net.pt',weights_only=True,map_location='cpu')
    else:baseck=torch.load(OUT/'_build/state_dev.pt',weights_only=True,map_location='cpu')
    t0=time.time();pt=state_predict(x[ids],baseck);print(tag,'base predictions ready',time.time()-t0,flush=True)
    f=make_features(x,ids,4);mu=f.mean(0,dtype='float64');sd=f.std(0,dtype='float64');sd[sd<1e-5]=1
    # Normalize in batches to avoid a transient float64 copy of all features.
    for start in range(0,len(f),20000):f[start:start+20000]=(f[start:start+20000]-mu)/sd
    target=(y[ids]-pt)[:,::4].reshape(-1);ym=float(target.mean());gram=np.zeros((D,D));cross=np.zeros(D)
    for start in range(0,len(f),10000):
        z=f[start:start+10000].astype('float64');gram+=z.T@z;cross+=z.T@(target[start:start+10000]-ym)
    gram.flat[::D+1]+=100.;coef=solve(gram,cross,assume_a='pos');pars={'mean':mu,'std':sd,'coef':coef,'intercept':ym}
    dest=DEST if refit else OUT/'_build';np.savez(dest/('memory_ridge.npz'),**pars)
    residual=target-(f@coef+ym).astype('float32');tt=torch.from_numpy(f);yy=torch.from_numpy(residual)
    if not refit:
        fv=make_features(x,va,1)
        for start in range(0,len(fv),20000):fv[start:start+20000]=(fv[start:start+20000]-mu)/sd
        pv=np.load(OUT/'_build/state_val.npy');bv=pv+(fv@coef+ym).reshape(-1,96)
        print('memory ridge validation',float(np.abs(bv-y[va]).mean()),'setup_seconds',time.time()-t0,flush=True)
    torch.manual_seed(20261229);net=MemoryNet();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-4)
    milestones=[30,50,70] if not refit else cfg['memory_full_milestones'];best=1e9;bestep=0;history=[]
    for ep in range(1,epochs+1):
        net.train();total=0.
        for ix in torch.randperm(len(tt)).split(4096):
            opt.zero_grad(set_to_none=True);loss=nn.functional.smooth_l1_loss(net(tt[ix]),yy[ix],beta=.1);loss.backward();opt.step();total+=loss.item()*len(ix)
        if ep in milestones:
            for g in opt.param_groups:g['lr']*=.5
        row={'epoch':ep,'training_loss':total/len(tt),'seconds':time.time()-t0}
        if not refit:
            vp=bv+predict_net(net,fv).reshape(-1,96);score=float(np.abs(vp-y[va]).mean());row['validation_mae']=score
            if score<best:
                best=score;bestep=ep;torch.save({'state_dict':net.state_dict(),'epoch':ep,'seed':20261229},OUT/'_build/memory_net.pt');np.save(OUT/'_build/memory_val.npy',vp)
            row['best_validation_mae']=best
        history.append(row);(OUT/f'_build/{tag}_history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
        if ep%2==0 or ep==1:print(tag,row,flush=True)
        if not refit and ep-bestep>=18:break
    if refit:torch.save({'state_dict':net.state_dict(),'epoch':epochs,'seed':20261229},DEST/'memory_net.pt')
    else:print('MEMORY SELECTED',best,bestep,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--develop',action='store_true');ap.add_argument('--refit',action='store_true');ap.add_argument('--epochs',type=int,default=90);a=ap.parse_args();train(a.refit,a.epochs)

