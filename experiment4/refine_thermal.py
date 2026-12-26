"""Warm-start a two-stage causal thermal network; no reference CSV is read.

python refine_thermal.py --epochs 120
python refine_thermal.py --refit
python refine_thermal.py --predict-only
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='6'
import argparse,json,time,csv,hashlib,math
import numpy as np
import torch
from torch import nn
from explore_models import OUT,ROOT,load_split,basis
from optimize_state import ThermalStateNet,eval_net
torch.set_num_threads(6)
DEST=OUT/'models_refined';DEST.mkdir(exist_ok=True)

def scan(a,f,initial):
    result=[];state=initial
    for start in range(0,a.shape[1],24):
        aa=a[:,start:start+24];ff=f[:,start:start+24];prod=aa.cumprod(1)
        ss=prod*(state[:,None,:]+((1-aa)*ff/prod).cumsum(1))
        result.append(ss);state=ss[:,-1]
    return torch.cat(result,1)

class CascadeThermalNet(nn.Module):
    def __init__(self):
        super().__init__();self.base=ThermalStateNet(32)
        self.forcing2=nn.Sequential(nn.Linear(62,48),nn.SiLU(),nn.Linear(48,32))
        self.gate2=nn.Sequential(nn.Linear(6,16),nn.SiLU(),nn.Linear(16,32))
        nn.init.zeros_(self.gate2[-1].weight);nn.init.zeros_(self.gate2[-1].bias)
        rates=torch.linspace(.6,.995,32);self.rate2=nn.Parameter(torch.logit((rates-.5)/.4995))
        self.init2=nn.Linear(30,32)
        self.correct=nn.Sequential(nn.Linear(94,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.correct[-1].weight);nn.init.zeros_(self.correct[-1].bias)
    def forward(self,u):
        b=self.base;a=.5+.4995*torch.sigmoid(b.rate+b.gate(u[:,:,:6]))
        s1=scan(a,b.forcing(u),b.init(u[:,0]));z=torch.cat([u,s1],-1)
        a2=.5+.4995*torch.sigmoid(self.rate2+self.gate2(u[:,:,:6]))
        s2=scan(a2,self.forcing2(z),self.init2(u[:,0]))
        return (b.readout(z)+self.correct(torch.cat([z,s2],-1))).squeeze(-1)[:,72:]

def checkpoint(net,mu,sd,ym,ys,epoch,seed,**extra):
    return dict(state_dict=net.state_dict(),mean=torch.from_numpy(mu),std=torch.from_numpy(sd),target_mean=ym,target_std=ys,epoch=epoch,seed=seed,**extra)

def predict(x,ck,batch=128):
    net=CascadeThermalNet();net.load_state_dict(ck['state_dict']);net.eval();pred=[]
    mu=ck['mean'].numpy();sd=ck['std'].numpy()
    with torch.no_grad():
        for i in range(0,len(x),batch):
            u=(basis(x[i:i+batch]).astype('float32')-mu)/sd
            pred.append(net(torch.from_numpy(u)).numpy()*ck['target_std']+ck['target_mean'])
    return np.concatenate(pred)

def train(epochs,refit=False):
    x,y,tr,va,ho=load_split();seed=20261228;torch.manual_seed(seed);np.random.seed(seed)
    if refit:
        config=json.loads((OUT/'精进实验指标.json').read_text(encoding='utf8'))
        # Keep epoch count: the selected architecture benefits from learning
        # over repeated full-record passes; validation specifies that budget.
        epochs=config['selected_epoch'];ids=np.arange(len(x))
        baseck=torch.load(OUT/'models_optimized/state_net.pt',weights_only=True,map_location='cpu')
    else:
        ids=tr;baseck=torch.load(OUT/'_build/state_dev.pt',weights_only=True,map_location='cpu')
    # Preserve the warm-start coordinate system, all derived from labeled fit
    # records. Full-refit base uses all-label normalization, never test moments.
    mu=baseck['mean'].numpy();sd=baseck['std'].numpy();ym=baseck['target_mean'];ys=baseck['target_std']
    u=(basis(x[ids]).astype('float32')-mu)/sd;tt=torch.from_numpy(u);target=torch.from_numpy((y[ids]-ym)/ys)
    uv=(basis(x[va]).astype('float32')-mu)/sd if not refit else None
    net=CascadeThermalNet();net.base.load_state_dict(baseck['state_dict'])
    basepars=list(net.base.parameters());other=[v for n,v in net.named_parameters() if not n.startswith('base.')]
    opt=torch.optim.AdamW([{'params':basepars,'lr':.0003},{'params':other,'lr':.001}],weight_decay=1e-5)
    history=[];best=float('inf');bestep=0;t0=time.time();name='refined_full' if refit else 'refined'
    schedule_epochs=120 if not refit else config['schedule_epochs']
    for ep in range(1,epochs+1):
        net.train();total=0.;count=0
        for ix in torch.randperm(len(tt)).split(256):
            opt.zero_grad(set_to_none=True);pred=net(tt[ix]);loss=nn.functional.smooth_l1_loss(pred,target[ix],beta=.02)
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();total+=loss.item()*len(ix);count+=len(ix)
        # Smooth decay rather than prematurely reducing the learning rate.
        ratio=.15+.85*(1+math.cos(math.pi*min(ep,schedule_epochs)/schedule_epochs))/2
        opt.param_groups[0]['lr']=.0003*ratio;opt.param_groups[1]['lr']=.001*ratio
        row={'epoch':ep,'training_loss':total/count,'seconds':time.time()-t0}
        if not refit:
            vp=eval_net(net,uv)*ys+ym;score=float(np.abs(vp-y[va]).mean());row['validation_mae']=score
            if score<best:
                best=score;bestep=ep
                torch.save(checkpoint(net,mu,sd,ym,ys,ep,seed,schedule_epochs=schedule_epochs),OUT/'_build/refined_dev.pt');np.save(OUT/'_build/refined_val.npy',vp)
            row['best_validation_mae']=best
        history.append(row);(OUT/f'_build/{name}_history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
        if ep%2==0 or ep==1:print(name,row,flush=True)
        if not refit and ep-bestep>=30:break
    if refit:
        torch.save(checkpoint(net,mu,sd,ym,ys,epochs,seed,schedule_epochs=schedule_epochs),DEST/'cascade.pt')
    else:
        print('VALIDATION SELECTED',best,bestep,flush=True)

def evaluate():
    x,y,tr,va,ho=load_split();ck=torch.load(OUT/'_build/refined_dev.pt',weights_only=True,map_location='cpu')
    vp=np.load(OUT/'_build/refined_val.npy');hp=predict(x[ho],ck)
    prior=np.load(OUT/'_build/optimized_evaluation.npz')
    # Select the small blend using validation labels only, then freeze it.
    from optimize_pipeline import choose_weights
    w,val=choose_weights([prior['validation_prediction'],vp],y[va]);blend=w[0]*prior['prediction']+w[1]*hp
    metrics={'selected_epoch':int(ck['epoch']),'schedule_epochs':int(ck['schedule_epochs']),'seed':int(ck['seed']),
      'split_seed':20261226,'counts':{'fit':len(tr),'validation':len(va),'historical_holdout':len(ho)},
      'validation_mae':float(np.abs(vp-y[va]).mean()),'historical_holdout_mae':float(np.abs(hp-y[ho]).mean()),
      'ensemble_weights_prior_cascade':w.tolist(),'ensemble_validation_mae':val,'ensemble_historical_holdout_mae':float(np.abs(blend-y[ho]).mean()),
      'previous_validation_mae':float(np.abs(prior['validation_prediction']-y[va]).mean()),'previous_holdout_mae':float(np.abs(prior['prediction']-y[ho]).mean()),
      'reference_score_user_reported':.6081,'test_mae':None,'reference_used_for_training':False,
      'full_refit_budget':'same selected cascade epochs and cosine schedule, starting with the all-label thermal base',
      'notes':'Repeatedly viewed historical holdout is a comparison, not a fresh blind test. Reference CSV contains predictions only; reported 0.6081 cannot be independently verified.'}
    e=np.abs(blend-y[ho]);metrics['horizon_mae']=[float(e[:,i:i+24].mean()) for i in range(0,96,24)]
    np.savez_compressed(OUT/'_build/refined_evaluation.npz',truth=y[ho],prediction=blend,cascade=hp,previous=prior['prediction'],validation_prediction=w[0]*prior['validation_prediction']+w[1]*vp,holdout_ids=ho)
    (OUT/'精进实验指标.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(metrics,ensure_ascii=False,indent=2),flush=True)

def submit():
    m=json.loads((OUT/'精进实验指标.json').read_text(encoding='utf8'));w=m['ensemble_weights_prior_cascade']
    ck=torch.load(DEST/'cascade.pt',weights_only=True,map_location='cpu');x=np.load(ROOT/'学生包/test_x.npy')
    from optimize_pipeline import optimized_predict
    oldcfg=json.loads((OUT/'models_optimized/ensemble.json').read_text(encoding='utf8'))
    def forecast(z):
        p=w[1]*predict(z,ck)
        if w[0]>1e-8:p+=w[0]*optimized_predict(z,np.array(oldcfg['weights']))
        return p
    p=forecast(x);assert p.shape==(3389,96) and np.isfinite(p).all()
    assert np.allclose(forecast(x[[7,0,3]]),p[[7,0,3]],atol=3e-5,rtol=0)
    with (ROOT/'学生包/sample_submission.csv').open(encoding='utf-8-sig',newline='') as f:sample=list(csv.reader(f))
    dest=OUT/'student_submission_改进版.csv'
    with dest.open('w',encoding='utf8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(sample[0])
        for row,values in zip(sample[1:],p):writer.writerow([row[0]]+[f'{v:.6f}' for v in values])
    with dest.open(encoding='utf8',newline='') as f:actual=list(csv.reader(f))
    assert actual[0]==sample[0] and [r[0] for r in actual[1:]]==[r[0] for r in sample[1:]] and all(len(r)==97 for r in actual)
    m['submission_checks']={'path':dest.name,'rows':3389,'prediction_columns':96,'finite_values':int(np.isfinite(p).sum()),'header_ids_match':True,'record_reordering_check':True,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
    (OUT/'精进实验指标.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf8');print('SUBMISSION',m['submission_checks'],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=120);ap.add_argument('--refit',action='store_true');ap.add_argument('--predict-only',action='store_true');ap.add_argument('--evaluate',action='store_true');a=ap.parse_args()
    if a.predict_only:submit()
    elif a.evaluate:evaluate()
    elif a.refit:train(a.epochs,True);submit()
    else:train(a.epochs);evaluate()

