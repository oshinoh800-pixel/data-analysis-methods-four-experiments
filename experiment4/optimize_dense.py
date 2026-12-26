"""Test denser supervised horizon sampling while retaining the frozen split.

The prior model remains untouched. Hyperparameters are judged only on the
existing validation split. The independent holdout is opened only after the
validation-selected checkpoint has been frozen.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='6'
import json,time
import numpy as np
import torch
from torch import nn
from scipy.linalg import solve
from explore_models import OUT,load_split,features
from train_residual import ResidualNet,predict_net
torch.set_num_threads(6)
SEED=20261226;STRIDE=2;ALPHA=.001;BATCH_RECORDS=64
def batches(ids,size):
    for i in range(0,len(ids),size):yield ids[i:i+size]
def fbatch(x,ids):return features(x[ids],stride=STRIDE).reshape(-1,275)
def predict_records(x,ids,coef,intercept,mu,sd,net):
    out=[]
    for bid in batches(ids,96):
        # Validate at every hour, not only the sampled training positions.
        ff=features(x[bid]).reshape(-1,275)
        ff=((ff-mu)/sd).astype('float32')
        bb=(ff@coef+intercept).astype('float32')
        out.append((bb+predict_net(net,ff)).reshape(-1,96))
    return np.concatenate(out)
def main():
    x,y,tr,va,ho=load_split();t0=time.time()
    # Fit feature standardization and target mean from the fit fold only.
    s=np.zeros(275,dtype='float64');ss=np.zeros(275,dtype='float64');n=0
    for ids in batches(tr,96):
        f=fbatch(x,ids).astype('float64');s+=f.sum(0);ss+=(f*f).sum(0);n+=len(f)
    mu=s/n;sd=np.sqrt(np.maximum(ss/n-mu*mu,0));sd[sd<1e-5]=1
    ymean=float(y[tr,::STRIDE].mean())
    # Accumulate the small normal equations in chunks instead of keeping
    # hundreds of megabytes of dense features in memory.
    gram=np.zeros((275,275),dtype='float64');cross=np.zeros(275,dtype='float64')
    for ids in batches(tr,96):
        f=(fbatch(x,ids).astype('float64')-mu)/sd;target=y[ids,::STRIDE].reshape(-1).astype('float64')-ymean
        gram+=f.T@f;cross+=f.T@target
    gram.flat[::276]+=ALPHA
    coef=solve(gram,cross,assume_a='pos',check_finite=False);intercept=ymean
    np.savez(OUT/'_build/dense_ridge.npz',coef=coef,intercept=intercept,mean=mu,std=sd,stride=STRIDE,alpha=ALPHA)
    # Cache normalized rows once; training epochs reuse them.
    trainf=np.empty((len(tr)*(96//STRIDE),275),dtype='float32')
    pos=0
    for ids in batches(tr,96):
        f=((fbatch(x,ids)-mu)/sd).astype('float32');trainf[pos:pos+len(f)]=f;pos+=len(f)
    basetrain=(trainf@coef+intercept).astype('float32')
    trainres=torch.from_numpy(y[tr,::STRIDE].reshape(-1)-basetrain)
    train_tensor=torch.from_numpy(trainf)
    valf=((features(x[va]).reshape(-1,275)-mu)/sd).astype('float32')
    valbase=(valf@coef+intercept).astype('float32')
    # Online neural-network fit. A record minibatch carries all 48 sampled
    # horizons; validation always uses all 96.
    torch.manual_seed(SEED);np.random.seed(SEED);net=ResidualNet();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    best=float('inf');best_epoch=0;history=[];patience=0
    devx=x[va];devy=y[va]
    for epoch in range(1,51):
        net.train();order=torch.randperm(len(train_tensor));total=0.;count=0
        for ids in order.split(4096):
            inp=train_tensor[ids];res=trainres[ids]
            opt.zero_grad(set_to_none=True);loss=nn.functional.smooth_l1_loss(net(inp),res,beta=.2)
            loss.backward();opt.step();total+=loss.item()*len(res);count+=len(res)
        if epoch in [25,40]:
            for g in opt.param_groups:g['lr']*=.4
        # Validation is evaluated at all 96 horizons.
        vp=(valbase+predict_net(net,valf)).reshape(-1,96)
        score=float(np.abs(vp-devy).mean());row={'epoch':epoch,'training_huber':total/count,'validation_mae':score,'seconds':time.time()-t0};history.append(row)
        if score<best:
            best=score;best_epoch=epoch;patience=0
            torch.save({'state_dict':net.state_dict(),'epoch':epoch,'seed':SEED,'dim':275,'stride':STRIDE},OUT/'_build/dense_net.pt')
            np.save(OUT/'_build/dense_val.npy',vp)
        else:patience+=1
        print(row,'best',best,'epoch',best_epoch,flush=True)
        (OUT/'_build/dense_history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
        if patience>=10:break
    # Only now open the preserved holdout to compare with V3.
    ck=torch.load(OUT/'_build/dense_net.pt',weights_only=True,map_location='cpu');net.load_state_dict(ck['state_dict'])
    holdx=x[ho];truth=y[ho];pred=predict_records(holdx,np.arange(len(ho)),coef,intercept,mu,sd,net)
    previous=np.load(OUT/'_build/evaluation.npz')
    prior=previous['prediction'];oldval=np.load(OUT/'_build/residual_val.npy')
    result={'stride':STRIDE,'best_epoch':best_epoch,'old_validation_mae':float(np.abs(oldval-y[va]).mean()),'new_validation_mae':best,
       'old_holdout_mae':float(np.abs(prior-truth).mean()),'new_holdout_mae':float(np.abs(pred-truth).mean()),
       'fit_records':len(tr),'validation_records':len(va),'holdout_records':len(ho),'seed':SEED,
       'improvement_holdout':float(np.abs(prior-truth).mean()-np.abs(pred-truth).mean()),'history':history}
    (OUT/'_build/dense_comparison.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    np.savez_compressed(OUT/'_build/dense_evaluation.npz',prediction=pred,truth=truth,holdout_ids=ho,validation_prediction=oldval,dense_validation=np.load(OUT/'_build/dense_val.npy'))
    print('FINAL COMPARISON',json.dumps({k:v for k,v in result.items() if k!='history'},indent=2),flush=True)
if __name__=='__main__':main()

