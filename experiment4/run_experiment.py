"""实验四：训练、独立留出评估、全训练集重训和合规提交。
python run_experiment.py                # 重做实验，包含验证集选轮数
python run_experiment.py --reuse-dev    # 使用已保存的验证阶段结果
python run_experiment.py --predict-only # 使用 models/，仅预测
预处理参数和模型只来自训练记录；测试记录相互独立。
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='6'
import argparse,csv,json,time,hashlib,platform
import numpy as np
import scipy,sklearn,torch
from sklearn.linear_model import Ridge
from explore_models import OUT,ROOT,load_split,features
from train_residual import ResidualNet,predict_net
SEED=20261226
torch.set_num_threads(6)
MODEL_DIR=OUT/'models';MODEL_DIR.mkdir(exist_ok=True)
def mae(y,p):return float(np.mean(np.abs(y.astype('float64')-p)))
def ridge_predict(x,params):return (((x-params['mean'])/params['std'])@params['coef']+params['intercept']).astype('float32')
def predict(x,params,net,record_batch=128):
    """Stateless per-record transformation; batching affects memory only."""
    chunks=[];net.eval()
    for start in range(0,len(x),record_batch):
        f=features(x[start:start+record_batch]).reshape(-1,275)
        f=(f-params['mean'])/params['std']
        base=(f@params['coef']+params['intercept']).astype('float32')
        chunks.append((base+predict_net(net,f)).reshape(-1,96))
    return np.concatenate(chunks)
def write_submission(pred):
    with open(ROOT/'学生包/sample_submission.csv',encoding='utf-8-sig',newline='') as f:sample=list(csv.reader(f))
    assert pred.shape==(3389,96) and np.isfinite(pred).all()
    assert sample[0]==['sample_id']+[f'y_step_{j}' for j in range(1,97)]
    assert [r[0] for r in sample[1:]]==[str(i) for i in range(3389)]
    dest=OUT/'submission.csv'
    with dest.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(sample[0])
        for row,p in zip(sample[1:],pred):w.writerow([row[0]]+[f'{v:.6f}' for v in p])
    with dest.open(encoding='utf8',newline='') as f:actual=list(csv.reader(f))
    assert actual[0]==sample[0] and len(actual)==3390 and all(len(r)==97 for r in actual)
    assert [r[0] for r in actual[1:]]==[r[0] for r in sample[1:]]
    vals=np.array([r[1:] for r in actual[1:]],dtype='float64')
    assert vals.shape==(3389,96) and np.isfinite(vals).all()
    return {'path':dest.name,'rows':3389,'target_columns':96,'finite_values':int(vals.size),'header_matches_template':True,'ids_match_template':True,'encoding':'UTF-8 without BOM','sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
def load_final():
    pars=dict(np.load(MODEL_DIR/'thermal_ridge.npz'))
    ck=torch.load(MODEL_DIR/'residual.pt',weights_only=True,map_location='cpu')
    net=ResidualNet();net.load_state_dict(ck['state_dict']);return pars,net
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--reuse-dev',action='store_true');ap.add_argument('--predict-only',action='store_true');args=ap.parse_args()
    if args.predict_only:
        pars,net=load_final();test=np.load(ROOT/'学生包/test_x.npy');print(json.dumps(write_submission(predict(test,pars,net)),ensure_ascii=False,indent=2));return
    started=time.time()
    if not args.reuse_dev:
        from train_residual import main as develop
        develop()
    x,y,tr,va,ho=load_split();assert np.isfinite(x).all() and np.isfinite(y).all()
    np.savez(OUT/'_build/split.npz',train=tr,validation=va,holdout=ho)
    history=json.loads((OUT/'_build/residual_history.json').read_text(encoding='utf8'))
    ck=torch.load(OUT/'_build/residual_dev.pt',weights_only=True,map_location='cpu')
    net=ResidualNet();net.load_state_dict(ck['state_dict']);params=dict(np.load(OUT/'_build/thermal_dev.npz'));best_epoch=int(ck['epoch'])
    pv=np.load(OUT/'_build/residual_val.npy');pt=np.load(OUT/'_build/thermal_val.npy')
    # Baselines fit on the same fit fold. Holdout is not used for model choice.
    ftr=features(x[tr],'local',stride=4).reshape(-1,30).astype('float64');flv=features(x[va],'local').reshape(-1,30).astype('float64');flh=features(x[ho],'local').reshape(-1,30).astype('float64')
    mu=ftr.mean(0);sd=ftr.std(0);sd[sd<1e-5]=1
    local=Ridge(alpha=100).fit((ftr-mu)/sd,y[tr,::4].ravel())
    local_v=local.predict((flv-mu)/sd).reshape(-1,96);local_h=local.predict((flh-mu)/sd).reshape(-1,96);const=y[tr].mean(0)
    hp=predict(x[ho],params,net);hthermal=[]
    for start in range(0,len(ho),128):hthermal.append(ridge_predict(features(x[ho[start:start+128]]).reshape(-1,275),params).reshape(-1,96))
    hthermal=np.concatenate(hthermal)
    rows=[{'version':'V0','method':'逐预测时距均值','validation_mae':mae(y[va],const),'holdout_mae':mae(y[ho],const)},
          {'version':'V1','method':'局部计划非线性 Ridge','validation_mae':mae(y[va],local_v),'holdout_mae':mae(y[ho],local_h)},
          {'version':'V2','method':'模式记忆与热惯性 Ridge','validation_mae':mae(y[va],pt),'holdout_mae':mae(y[ho],hthermal)},
          {'version':'V3','method':'热惯性 Ridge 加残差网络','validation_mae':mae(y[va],pv),'holdout_mae':mae(y[ho],hp)}]
    for row in rows:print(row,flush=True)
    np.savez_compressed(OUT/'_build/evaluation.npz',holdout_ids=ho,truth=y[ho],prediction=hp,thermal=hthermal,validation_ids=va,validation_prediction=pv)
    per_record=np.abs(hp-y[ho]).mean(1);se=float(per_record.std(ddof=1)/np.sqrt(len(ho)))
    # Freeze epochs from validation and refit preprocessing and weights on labeled data only.
    f=features(x,stride=4).reshape(-1,275);mu=f.mean(0);sd=f.std(0);sd[sd<1e-5]=1;f=(f-mu)/sd;target=y[:,::4].ravel()
    ridge=Ridge(alpha=.001).fit(f.astype('float64'),target.astype('float64'));base=ridge.predict(f).astype('float32')
    np.savez(MODEL_DIR/'thermal_ridge.npz',coef=ridge.coef_,intercept=ridge.intercept_,mean=mu,std=sd)
    torch.manual_seed(SEED);np.random.seed(SEED);net=ResidualNet();optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    tf=torch.from_numpy(f);residual=torch.from_numpy(target-base);full_history=[]
    for epoch in range(1,best_epoch+1):
        net.train();total=0.;count=0
        for idx in torch.randperm(len(tf)).split(4096):
            optimizer.zero_grad(set_to_none=True);loss=torch.nn.functional.smooth_l1_loss(net(tf[idx]),residual[idx],beta=.2);loss.backward();optimizer.step();total+=loss.item()*len(idx);count+=len(idx)
        if epoch in [25,40,50]:
            for group in optimizer.param_groups:group['lr']*=.4
        full_history.append({'epoch':epoch,'training_huber':total/count})
        if epoch%5==0 or epoch==best_epoch:print('full training',full_history[-1],flush=True)
    torch.save({'state_dict':net.state_dict(),'epoch':best_epoch,'seed':SEED,'dim':275},MODEL_DIR/'residual.pt');del f,tf
    pars=dict(np.load(MODEL_DIR/'thermal_ridge.npz'))
    # Test data enters only after model selection and refit are complete.
    test=np.load(ROOT/'学生包/test_x.npy');pred=predict(test,pars,net)
    assert np.allclose(predict(test[[7,0,3]],pars,net),pred[[7,0,3]],atol=2e-5,rtol=0)
    assert np.allclose(predict(test[0:1],pars,net)[0],pred[0],atol=2e-5,rtol=0)
    check=write_submission(pred)
    metrics={'seed':SEED,'split_counts':{'fit':len(tr),'validation':len(va),'holdout':len(ho)},'split_method':'numpy default_rng(seed).permutation; first 9571 fit, next 2051 validation, last 2051 holdout','versions':rows,'best_epoch':best_epoch,'holdout_mae_approx_95ci':[mae(y[ho],hp)-1.96*se,mae(y[ho],hp)+1.96*se],'holdout_horizon_mae':np.abs(hp-y[ho]).mean(0).tolist(),'validation_history':history,'full_training_history':full_history,'submission_checks':check,'test_batch_and_reorder_invariance':True,'features':{'count':275,'basis':30,'decay':[0.,.5,.8,.9,.95,.975,.99,.995],'initial_state_decay':[.8,.95,.975,.99,.995],'training_horizon_stride':4},'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'scikit_learn':sklearn.__version__,'torch':str(torch.__version__),'device':'CPU','threads':6},'stage_seconds':time.time()-started,'test_score':None}
    (OUT/'实验指标.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf8');print('COMPLETED',json.dumps(check,ensure_ascii=False),flush=True)
if __name__=='__main__':main()

