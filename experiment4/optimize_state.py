"""Learn plan-dependent causal thermal states with full-sequence supervision.
No previous oil-temperature observation is an input during training or inference.
The fixed original validation split selects the checkpoint; no holdout in develop.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='6'
import argparse,time,json
import numpy as np
import torch
from torch import nn
from explore_models import OUT,load_split,basis
torch.set_num_threads(6)
class ThermalStateNet(nn.Module):
    def __init__(self,states=32):
        super().__init__();self.states=states
        self.forcing=nn.Sequential(nn.Linear(30,48),nn.SiLU(),nn.Linear(48,states))
        self.gate=nn.Linear(6,states,bias=False);nn.init.zeros_(self.gate.weight)
        rates=torch.linspace(.6,.995,states)
        self.rate=nn.Parameter(torch.logit((rates-.5)/.4995))
        self.readout=nn.Sequential(nn.Linear(states+30,64),nn.SiLU(),nn.Linear(64,1))
        self.init=nn.Linear(30,states)
    def forward(self,u):
        forcing=self.forcing(u)
        decay=.5+.4995*torch.sigmoid(self.rate+self.gate(u[:,:,:6]))
        state=self.init(u[:,0]);segments=[]
        # Chunked closed-form recurrence is mathematically identical to
        # s_t=a_t*s_(t-1)+(1-a_t)*f_t; 24-step chunks avoid numerical underflow.
        for start in range(0,u.shape[1],24):
            a=decay[:,start:start+24];f=forcing[:,start:start+24]
            prod=torch.cumprod(a,dim=1)
            st=prod*(state[:,None,:]+torch.cumsum((1-a)*f/prod,dim=1))
            segments.append(st);state=st[:,-1]
        states=torch.cat(segments,dim=1)
        return self.readout(torch.cat([u,states],dim=-1)).squeeze(-1)[:,72:]
def eval_net(net,u,batch=256):
    net.eval();out=[]
    with torch.no_grad():
        for i in range(0,len(u),batch):out.append(net(torch.from_numpy(u[i:i+batch])).numpy())
    return np.concatenate(out)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=60);ap.add_argument('--seed',type=int,default=20261227);args=ap.parse_args()
    torch.manual_seed(args.seed);np.random.seed(args.seed)
    x,y,tr,va,ho=load_split();t0=time.time()
    ut=basis(x[tr]).astype('float32');uv=basis(x[va]).astype('float32')
    mu=ut.mean((0,1));sd=ut.std((0,1));sd[sd<1e-5]=1
    ut=(ut-mu)/sd;uv=(uv-mu)/sd;ym=float(y[tr].mean());ys=float(y[tr].std())
    target=torch.from_numpy((y[tr]-ym)/ys);tt=torch.from_numpy(ut)
    net=ThermalStateNet();opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.00001)
    best=1e9;best_ep=0;history=[]
    for epoch in range(1,args.epochs+1):
        net.train();total=0.;count=0
        for ids in torch.randperm(len(tt)).split(256):
            opt.zero_grad(set_to_none=True);pred=net(tt[ids]);loss=nn.functional.smooth_l1_loss(pred,target[ids],beta=.05)
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();total+=loss.item()*len(ids);count+=len(ids)
        if epoch in [20,35,50]:
            for g in opt.param_groups:g['lr']*=.4
        vp=eval_net(net,uv)*ys+ym;score=float(np.abs(vp-y[va]).mean())
        row={'epoch':epoch,'validation_mae':score,'training_loss':total/count,'seconds':time.time()-t0};history.append(row)
        if score<best:
            best=score;best_ep=epoch
            torch.save({'state_dict':net.state_dict(),'epoch':epoch,'seed':args.seed,'states':32,'mean':torch.from_numpy(mu),'std':torch.from_numpy(sd),'target_mean':ym,'target_std':ys},OUT/'_build/state_dev.pt')
            np.save(OUT/'_build/state_val.npy',vp)
        (OUT/'_build/state_history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
        print(row,'BEST',best,'epoch',best_ep,flush=True)
        if epoch-best_ep>=12:break
    print('STATE FINAL',best,best_ep,flush=True)
if __name__=='__main__':main()

