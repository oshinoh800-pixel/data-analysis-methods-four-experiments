"""Optimized workflow: validation selection, frozen ensemble, refit, predict.

python optimize_pipeline.py               # rerun optimization and produce CSV
python optimize_pipeline.py --reuse-dev   # use saved development checkpoints
python optimize_pipeline.py --predict-only

Original results stay in place. New models and output have separate names.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='6'
import argparse,csv,hashlib,json,platform,sys,time
import numpy as np
import torch
from torch import nn
from scipy.optimize import minimize
from scipy.linalg import solve
from explore_models import OUT,ROOT,load_split,features,basis
from train_residual import ResidualNet,predict_net
from optimize_state import ThermalStateNet,eval_net
from run_experiment import load_final,predict as old_predict
torch.set_num_threads(6)
DEST=OUT/'models_optimized';DEST.mkdir(exist_ok=True)
def mae(y,p):return float(np.mean(np.abs(y.astype('float64')-p)))
def dense_predict(x,pars,net):
    pred=[]
    for start in range(0,len(x),128):
        f=((features(x[start:start+128]).reshape(-1,275)-pars['mean'])/pars['std']).astype('float32')
        base=(f@pars['coef']+pars['intercept']).astype('float32');pred.append((base+predict_net(net,f)).reshape(-1,96))
    return np.concatenate(pred)
def state_predict(x,ck):
    net=ThermalStateNet(ck['states']);net.load_state_dict(ck['state_dict'])
    mu=ck['mean'].numpy();sd=ck['std'].numpy();pred=[]
    for start in range(0,len(x),128):
        u=(basis(x[start:start+128]).astype('float32')-mu)/sd
        pred.append(eval_net(net,u)*ck['target_std']+ck['target_mean'])
    return np.concatenate(pred)
def choose_weights(predictions,y):
    # A small simplex: coefficients cannot extrapolate outside model forecasts.
    flat=np.stack([p.reshape(-1) for p in predictions],axis=1).astype('float64');target=y.reshape(-1).astype('float64')
    def loss(w):return np.abs(flat@w-target).mean()
    def grad(w):return (flat*np.sign(flat@w-target)[:,None]).mean(0)
    result=minimize(loss,np.ones(len(predictions))/len(predictions),jac=grad,method='SLSQP',bounds=[(0,1)]*len(predictions),constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones_like(w)}],options={'maxiter':100,'ftol':1e-11})
    assert result.success,result.message
    w=np.maximum(result.x,0);w/=w.sum();return w,float(loss(w))
def refit_dense(x,y,epochs,milestones):
    # First compute the training-only normalization on the full label set.
    f=features(x,stride=2).reshape(-1,275);mu=f.mean(0,dtype='float64');sd=f.std(0,dtype='float64');sd[sd<1e-5]=1
    f=((f-mu)/sd).astype('float32');yt=y[:,::2].reshape(-1);ym=float(yt.mean())
    gram=np.zeros((275,275));cross=np.zeros(275)
    for i in range(0,len(f),20000):
        z=f[i:i+20000].astype('float64');gram+=z.T@z;cross+=z.T@(yt[i:i+20000]-ym)
    gram.flat[::276]+=.001;coef=solve(gram,cross,assume_a='pos')
    pars={'coef':coef,'intercept':ym,'mean':mu,'std':sd};np.savez(DEST/'dense_ridge.npz',**pars)
    target=torch.from_numpy(yt-(f@coef+ym).astype('float32'));tensor=torch.from_numpy(f)
    torch.manual_seed(20261226);net=ResidualNet();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    for ep in range(1,epochs+1):
        net.train()
        for ids in torch.randperm(len(tensor)).split(4096):
            opt.zero_grad(set_to_none=True);loss=nn.functional.smooth_l1_loss(net(tensor[ids]),target[ids],beta=.2);loss.backward();opt.step()
        if ep in milestones:
            for g in opt.param_groups:g['lr']*=.4
        if ep%5==0 or ep==epochs:print('full dense epoch',ep,'/',epochs,flush=True)
    torch.save({'state_dict':net.state_dict(),'epoch':epochs,'seed':20261226},DEST/'dense_net.pt')
def refit_state(x,y,epochs,seed,milestones):
    u=basis(x).astype('float32');mu=u.mean((0,1));sd=u.std((0,1));sd[sd<1e-5]=1;u=(u-mu)/sd
    ym=float(y.mean());ys=float(y.std());target=torch.from_numpy((y-ym)/ys);tensor=torch.from_numpy(u)
    torch.manual_seed(seed);net=ThermalStateNet();opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.00001)
    hist=[];t0=time.time()
    for ep in range(1,epochs+1):
        net.train();total=0.;count=0
        for ids in torch.randperm(len(tensor)).split(256):
            opt.zero_grad(set_to_none=True);loss=nn.functional.smooth_l1_loss(net(tensor[ids]),target[ids],beta=.05);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();total+=loss.item()*len(ids);count+=len(ids)
        if ep in milestones:
            for g in opt.param_groups:g['lr']*=.4
        hist.append({'epoch':ep,'training_loss':total/count,'seconds':time.time()-t0})
        if ep%5==0 or ep==epochs:print('full state',hist[-1],'/',epochs,flush=True)
        (OUT/'_build/state_full_history.json').write_text(json.dumps(hist,indent=2),encoding='utf8')
    ck={'state_dict':net.state_dict(),'epoch':epochs,'seed':seed,'states':32,'mean':torch.from_numpy(mu),'std':torch.from_numpy(sd),'target_mean':ym,'target_std':ys}
    torch.save(ck,DEST/'state_net.pt')
def optimized_predict(x,weights):
    oldpars,oldnet=load_final();out=weights[0]*old_predict(x,oldpars,oldnet)
    dp=dict(np.load(DEST/'dense_ridge.npz'));dc=torch.load(DEST/'dense_net.pt',weights_only=True,map_location='cpu');dn=ResidualNet();dn.load_state_dict(dc['state_dict'])
    out+=weights[1]*dense_predict(x,dp,dn)
    sc=torch.load(DEST/'state_net.pt',weights_only=True,map_location='cpu');out+=weights[2]*state_predict(x,sc)
    return out
def submission(pred):
    with open(ROOT/'学生包/sample_submission.csv',encoding='utf-8-sig',newline='') as f:sample=list(csv.reader(f))
    assert pred.shape==(3389,96) and np.isfinite(pred).all()
    dest=OUT/'submission_optimized.csv'
    with dest.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(sample[0])
        for row,p in zip(sample[1:],pred):w.writerow([row[0]]+[f'{v:.6f}' for v in p])
    with dest.open(encoding='utf8',newline='') as f:actual=list(csv.reader(f))
    assert actual[0]==sample[0] and len(actual)==len(sample) and all(len(r)==97 for r in actual)
    assert [r[0] for r in actual[1:]]==[r[0] for r in sample[1:]]
    assert np.isfinite(np.array([r[1:] for r in actual[1:]],dtype=float)).all()
    return {'path':dest.name,'rows':3389,'target_columns':96,'finite_values':325344,'encoding':'UTF-8 without BOM','header_and_ids_match':True,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--reuse-dev',action='store_true');ap.add_argument('--predict-only',action='store_true');args=ap.parse_args()
    if args.predict_only:
        cfg=json.loads((DEST/'ensemble.json').read_text(encoding='utf8'));test=np.load(ROOT/'学生包/test_x.npy');print(submission(optimized_predict(test,np.array(cfg['weights']))));return
    # A fresh checkout may contain final weights but no development arrays.
    # Recreate the reference experiment in that case instead of depending on
    # undocumented files left by an earlier interactive session.
    if not (OUT/'_build/evaluation.npz').exists() or not (OUT/'models/residual.pt').exists():
        from run_experiment import main as reference_experiment
        oldargv=sys.argv;sys.argv=[sys.argv[0]]
        try:reference_experiment()
        finally:sys.argv=oldargv
    if not args.reuse_dev:
        from optimize_dense import main as dense_develop
        from optimize_state import main as state_develop
        oldargv=sys.argv;sys.argv=[sys.argv[0]]
        try:dense_develop();state_develop()
        finally:sys.argv=oldargv
    x,y,tr,va,ho=load_split();prior=np.load(OUT/'_build/evaluation.npz');dv=np.load(OUT/'_build/dense_val.npy');sv=np.load(OUT/'_build/state_val.npy');ov=prior['validation_prediction']
    assert np.array_equal(prior['validation_ids'],va) and np.array_equal(prior['holdout_ids'],ho)
    weights,val_mae=choose_weights([ov,dv,sv],y[va])
    dck=torch.load(OUT/'_build/dense_net.pt',weights_only=True,map_location='cpu');sck=torch.load(OUT/'_build/state_dev.pt',weights_only=True,map_location='cpu')
    # Match the validation-selected optimizer-update budget when the number
    # of labeled records increases, including learning-rate milestones.
    ratio=len(tr)/len(x)
    cfg={'order':['original_residual_stride4','dense_residual_stride2','learned_causal_states'],'weights':weights.tolist(),'validation_mae':val_mae,'dense_epochs':int(dck['epoch']),'state_epochs':int(sck['epoch']),'state_seed':int(sck['seed']),
      'full_dense_epochs':max(1,round(int(dck['epoch'])*ratio)),
      'full_state_epochs':max(1,round(int(sck['epoch'])*ratio)),
      'full_dense_milestones':[max(1,round(v*ratio)) for v in [25,40]],
      'full_state_milestones':[max(1,round(v*ratio)) for v in [20,35,50]],
      'refit_budget':'match approximate validation-selected number of optimizer updates by scaling epochs and LR milestones with fit_records / all_labeled_records'}
    (DEST/'ensemble.json').write_text(json.dumps(cfg,indent=2),encoding='utf8');print('FROZEN VALIDATION CONFIG',cfg,flush=True)
    # Frozen comparison on the same historical holdout, never used for fitting
    # weights or early stopping. It is not a new blind test after prior use.
    dpars=dict(np.load(OUT/'_build/dense_ridge.npz'));dnet=ResidualNet();dnet.load_state_dict(dck['state_dict'])
    dh=dense_predict(x[ho],dpars,dnet);sh=state_predict(x[ho],sck);oh=prior['prediction'];blend=weights[0]*oh+weights[1]*dh+weights[2]*sh
    vals=[ov,dv,sv,weights[0]*ov+weights[1]*dv+weights[2]*sv];holds=[oh,dh,sh,blend]
    names=cfg['order']+['validation_weighted_ensemble']
    comparisons=[{'model':name,'validation_mae':mae(y[va],pv),'comparison_holdout_mae':mae(y[ho],ph)} for name,pv,ph in zip(names,vals,holds)]
    old=mae(y[ho],oh);new=mae(y[ho],blend);difference=np.abs(oh-y[ho]).mean(1)-np.abs(blend-y[ho]).mean(1);se=float(difference.std(ddof=1)/np.sqrt(len(ho)))
    metrics={'selection':cfg,'comparisons':comparisons,'holdout_label':'固定保留集对照；沿用已在原实验查看过的记录，不是全新盲测','holdout_improvement_absolute':old-new,'holdout_improvement_percent':(old-new)/old*100,'paired_mean_improvement_approx_95ci':[float(difference.mean()-1.96*se),float(difference.mean()+1.96*se)],'split_counts':{'fit':9571,'validation':2051,'comparison_holdout':2051},'test_mae':None,'full_refit_records':13673,'workflow':['fit preprocessing on fit fold','early stop on validation only','choose nonnegative ensemble weights on validation only','freeze models and compare on historical holdout','refit selected components on all labeled records','predict each test sample independently']}
    print('COMPARISON',json.dumps(comparisons,indent=2),flush=True)
    np.savez_compressed(OUT/'_build/optimized_evaluation.npz',truth=y[ho],prediction=blend,original=oh,dense=dh,state=sh,holdout_ids=ho,validation_prediction=vals[-1])
    # Save usable evaluation before the longer all-label refits.
    (OUT/'优化实验指标.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf8')
    refit_dense(x,y,cfg['full_dense_epochs'],cfg['full_dense_milestones']);refit_state(x,y,cfg['full_state_epochs'],cfg['state_seed'],cfg['full_state_milestones'])
    test=np.load(ROOT/'学生包/test_x.npy');pred=optimized_predict(test,weights)
    assert np.allclose(optimized_predict(test[[7,0,3]],weights),pred[[7,0,3]],atol=3e-5,rtol=0)
    check=submission(pred);metrics['submission_checks']=check;metrics['test_record_independence_check']=True
    (OUT/'优化实验指标.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf8');print('OPTIMIZATION COMPLETE',json.dumps(check,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
