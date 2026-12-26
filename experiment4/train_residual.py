"""Develop a residual network using training/validation samples only."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='6'
import json,time,copy
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import Ridge
from explore_models import OUT,load_split,features
torch.set_num_threads(6)
class ResidualNet(nn.Module):
    def __init__(self,dim=275):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dim,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):return self.net(x).squeeze(-1)
def predict_net(net,a,batch=8192):
    net.eval()
    with torch.no_grad():return np.concatenate([net(torch.from_numpy(a[i:i+batch])).numpy() for i in range(0,len(a),batch)])
def main():
    torch.manual_seed(20261226);np.random.seed(20261226)
    x,y,tr,va,ho=load_split()
    print('Generating training-only features',flush=True)
    ft=features(x[tr],stride=4).reshape(-1,275)
    fv=features(x[va]).reshape(-1,275)
    yt=y[tr,::4].ravel();yv=y[va].ravel()
    mu=ft.mean(0);sd=ft.std(0);sd[sd<1e-5]=1
    ft=(ft-mu)/sd;fv=(fv-mu)/sd
    # float64 fit avoids float32 collinearity warnings.
    ridge=Ridge(alpha=.001).fit(ft.astype('float64'),yt.astype('float64'))
    pt=ridge.predict(ft).astype('float32');pv=ridge.predict(fv).astype('float32')
    np.savez(OUT/'_build/thermal_dev.npz',coef=ridge.coef_,intercept=ridge.intercept_,mean=mu,std=sd)
    np.save(OUT/'_build/thermal_val.npy',pv.reshape(-1,96))
    residual=torch.from_numpy(yt-pt);ftt=torch.from_numpy(ft)
    net=ResidualNet();optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    best=float('inf');best_epoch=0;history=[];t0=time.time()
    for epoch in range(1,61):
        net.train();order=torch.randperm(len(ftt));losses=[]
        for idx in order.split(4096):
            optimizer.zero_grad(set_to_none=True)
            p=net(ftt[idx]);loss=nn.functional.smooth_l1_loss(p,residual[idx],beta=.2)
            loss.backward();optimizer.step();losses.append(loss.item())
        if epoch in [25,40,50]:
            for group in optimizer.param_groups:group['lr']*=.4
        vp=pv+predict_net(net,fv)
        score=float(np.abs(vp-yv).mean())
        row={'epoch':epoch,'training_huber':float(np.mean(losses)),'validation_mae':score,'seconds':time.time()-t0}
        history.append(row)
        if score<best:
            best=score;best_epoch=epoch
            torch.save({'state_dict':net.state_dict(),'epoch':epoch,'seed':20261226,'dim':275},OUT/'_build/residual_dev.pt')
            np.save(OUT/'_build/residual_val.npy',vp.reshape(-1,96))
        print(row,'best',best,'epoch',best_epoch,flush=True)
        (OUT/'_build/residual_history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
        if epoch-best_epoch>=12:break
    print('DONE',best,best_epoch,flush=True)
if __name__=='__main__':main()

