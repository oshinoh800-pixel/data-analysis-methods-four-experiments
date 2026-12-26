"""Regularized low-dimensional nonlinear correction of long-window Ridge."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='6'
import argparse,json,time
import numpy as np
import torch
from torch import nn
from scipy.linalg import solve
from explore_models import OUT,ROOT,load_split
from long_memory import long_features,D
from memory_pipeline import make_features as unused
from optimize_pipeline import state_predict
from train_residual import predict_net
torch.set_num_threads(6)
DEST=OUT/'models_compact';DEST.mkdir(exist_ok=True)
# Keep the first six base variables at each memory scale; powers/interactions
# remain in the linear branch. Add squared terms at exponential scales.
KEEP=np.array([30*j+k for j in range(13) for k in range(6)]+
              [390+30*j+k for j in range(8) for k in range(11)]+
              [630+7*j+k for j in range(5) for k in range(6)]+
              [665+30*j+k for j in range(20) for k in range(6)],dtype=int)

class CompactNet(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Dropout(.05),nn.Linear(len(KEEP)+1,64),nn.SiLU(),nn.Dropout(.1),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):return self.net(x).squeeze(-1)

def transform(x,pbase,pars,stride=1):
    f=long_features(x,stride).reshape(-1,D);f=((f-pars['mean'])/pars['std']).astype('float32')
    linear=(f@pars['coef']+pars['intercept']).astype('float32')
    small=np.concatenate([f[:,KEEP],((pbase[:,::stride].reshape(-1)-36.8)/7.5)[:,None]],1)
    return small,linear

def predict(x,pars,net,baseck):
    result=[]
    for start in range(0,len(x),96):
        z=x[start:start+96];base=state_predict(z,baseck);small,lin=transform(z,base,pars)
        result.append(base+(lin+predict_net(net,small)).reshape(-1,96))
    return np.concatenate(result)

def train(epochs=100):
    x,y,tr,va,ho=load_split();baseck=torch.load(OUT/'_build/state_dev.pt',weights_only=True,map_location='cpu');pars=dict(np.load(OUT/'_build/long_ridge.npz'))
    pt=state_predict(x[tr],baseck);pv=np.load(OUT/'_build/state_val.npy');ft=np.empty((len(tr)*24,len(KEEP)+1),dtype='float32');target=np.empty(len(ft),dtype='float32')
    t0=time.time()
    for start in range(0,len(tr),96):
        ix=tr[start:start+96];small,linear=transform(x[ix],pt[start:start+96],pars,4);lo=start*24;hi=lo+len(small);ft[lo:hi]=small;target[lo:hi]=(y[ix]-pt[start:start+96])[:,::4].ravel()-linear
    fv=[];bv=[]
    for start in range(0,len(va),96):
        ix=va[start:start+96];small,linear=transform(x[ix],pv[start:start+96],pars);fv.append(small);bv.append(pv[start:start+96]+linear.reshape(-1,96))
    fv=np.concatenate(fv);bv=np.concatenate(bv);torch.manual_seed(20261230);net=CompactNet();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    tt=torch.from_numpy(ft);target=torch.from_numpy(target);best=1e9;bestep=0;history=[]
    for ep in range(1,epochs+1):
        net.train();total=0.
        for ix in torch.randperm(len(tt)).split(4096):
            opt.zero_grad(set_to_none=True);loss=nn.functional.smooth_l1_loss(net(tt[ix]),target[ix],beta=.1);loss.backward();opt.step();total+=loss.item()*len(ix)
        if ep in [30,50,70]:
            for g in opt.param_groups:g['lr']*=.5
        vp=bv+predict_net(net,fv).reshape(-1,96);score=float(np.abs(vp-y[va]).mean());row={'epoch':ep,'training_loss':total/len(tt),'validation_mae':score,'seconds':time.time()-t0};history.append(row)
        if score<best:
            best=score;bestep=ep;torch.save({'state_dict':net.state_dict(),'epoch':ep,'seed':20261230},OUT/'_build/compact_net.pt');np.save(OUT/'_build/compact_val.npy',vp)
        (OUT/'_build/compact_history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
        if ep%4==0 or ep==1:print('compact',row,'BEST',best,flush=True)
        if ep-bestep>=20:break
    print('COMPACT SELECTED',best,bestep,flush=True)

def refit(epochs,milestones):
    x,y,tr,va,ho=load_split();baseck=torch.load(OUT/'models_optimized/state_net.pt',weights_only=True,map_location='cpu')
    pt=state_predict(x,baseck);f=np.empty((len(x)*24,D),dtype='float32');t0=time.time()
    for start in range(0,len(x),96):f[start*24:(start+min(96,len(x)-start))*24]=long_features(x[start:start+96],4).reshape(-1,D)
    mu=f.mean(0,dtype='float64');sd=f.std(0,dtype='float64');sd[sd<1e-5]=1
    for start in range(0,len(f),10000):f[start:start+10000]=(f[start:start+10000]-mu)/sd
    target=(y-pt)[:,::4].ravel();ym=float(target.mean());gram=np.zeros((D,D));cross=np.zeros(D)
    for start in range(0,len(f),10000):
        z=f[start:start+10000].astype('float64');gram+=z.T@z;cross+=z.T@(target[start:start+10000]-ym)
    alpha=float(np.load(OUT/'_build/long_ridge.npz')['alpha']);gram.flat[::D+1]+=alpha;coef=solve(gram,cross,assume_a='pos')
    pars={'mean':mu,'std':sd,'coef':coef,'intercept':ym,'alpha':alpha};np.savez(DEST/'long_ridge.npz',**pars)
    target=(target-(f@coef+ym)).astype('float32');small=np.concatenate([f[:,KEEP],((pt[:,::4].ravel()-36.8)/7.5)[:,None]],1);del f
    tt=torch.from_numpy(small);yy=torch.from_numpy(target);torch.manual_seed(20261230);net=CompactNet();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01);history=[]
    for ep in range(1,epochs+1):
        net.train();total=0.
        for ix in torch.randperm(len(tt)).split(4096):
            opt.zero_grad(set_to_none=True);loss=nn.functional.smooth_l1_loss(net(tt[ix]),yy[ix],beta=.1);loss.backward();opt.step();total+=loss.item()*len(ix)
        if ep in milestones:
            for g in opt.param_groups:g['lr']*=.5
        row={'epoch':ep,'training_loss':total/len(tt),'seconds':time.time()-t0};history.append(row)
        if ep%5==0 or ep==epochs:print('full compact',row,flush=True)
        (OUT/'_build/compact_full_history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
    torch.save({'state_dict':net.state_dict(),'epoch':epochs,'seed':20261230},DEST/'compact_net.pt')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=100);a=ap.parse_args();train(a.epochs)
