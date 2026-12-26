"""Freeze validation-selected window model, compare, refit and write submission.

python finalize_refinement.py --select       # compare saved development model
python finalize_refinement.py --refit        # full-label refit and submission
python finalize_refinement.py --predict-only # reproduce CSV from saved weights
python finalize_refinement.py --develop      # reproduce development + all above
"""
import argparse,csv,json,hashlib,sys,subprocess
import numpy as np
import torch
from explore_models import OUT,ROOT,load_split
from memory_pipeline import MemoryNet,predict,train,DEST
from compact_memory import CompactNet,predict as compact_predict,refit as compact_refit,DEST as COMPACT_DEST
from long_memory import long_features,D as LONG_D
from optimize_pipeline import choose_weights,state_predict
torch.set_num_threads(6)

def load_components(develop=False):
    folder=OUT/'_build' if develop else DEST
    pars=dict(np.load(folder/'memory_ridge.npz'));ck=torch.load(folder/'memory_net.pt',weights_only=True,map_location='cpu')
    net=MemoryNet();net.load_state_dict(ck['state_dict'])
    basepath=OUT/'_build/state_dev.pt' if develop else OUT/'models_optimized/state_net.pt'
    base=torch.load(basepath,weights_only=True,map_location='cpu');return pars,net,base,ck

def select():
    x,y,tr,va,ho=load_split();pars,net,base,ck=load_components(True)
    memory_v=np.load(OUT/'_build/memory_val.npy');long_v=np.load(OUT/'_build/long_val.npy');compact_v=np.load(OUT/'_build/compact_val.npy')
    weights,val=choose_weights([memory_v,long_v,compact_v],y[va]);vp=sum(w*p for w,p in zip(weights,[memory_v,long_v,compact_v]))
    old=json.loads((OUT/'优化实验指标.json').read_text(encoding='utf8'))['comparisons'][-1]
    assert val<old['validation_mae'],'Window candidate did not improve validation.'
    # The candidate/checkpoint is frozen above, before predicting the historic
    # holdout. Its repeated prior use is recorded explicitly below.
    memory_h=predict(x[ho],pars,net,base);lp=dict(np.load(OUT/'_build/long_ridge.npz'));cn=CompactNet();cck=torch.load(OUT/'_build/compact_net.pt',weights_only=True,map_location='cpu');cn.load_state_dict(cck['state_dict'])
    compact_h=compact_predict(x[ho],lp,cn,base);long_h=[]
    for start in range(0,len(ho),96):
        z=x[ho[start:start+96]];f=((long_features(z).reshape(-1,LONG_D)-lp['mean'])/lp['std']).astype('float32');long_h.append(state_predict(z,base)+(f@lp['coef']+lp['intercept']).reshape(-1,96))
    long_h=np.concatenate(long_h);hp=sum(w*p for w,p in zip(weights,[memory_h,long_h,compact_h]));err=np.abs(hp-y[ho]);hold=float(err.mean())
    hist=json.loads((OUT/'_build/memory_history.json').read_text(encoding='utf8'))
    cascade=json.loads((OUT/'_build/refined_history.json').read_text(encoding='utf8'));cbest=min(cascade,key=lambda r:r['validation_mae'])
    probe=json.loads((OUT/'_build/memory_probe.json').read_text(encoding='utf8'))
    ep=int(ck['epoch']);ratio=len(tr)/len(x)
    metrics={'method':'learned thermal state with validation-weighted finite-memory corrections',
      'validation_mae':val,'historical_holdout_mae':hold,'test_mae':None,
      'previous_validation_mae':old['validation_mae'],'previous_holdout_mae':old['comparison_holdout_mae'],
      'improvement_percent_on_historical_holdout':(old['comparison_holdout_mae']-hold)/old['comparison_holdout_mae']*100,
      'reference':{'filename':'student_submission.csv','user_reported_platform_mae':.6081,'independently_verified':False,'used_for_training_or_selection':False,'rows':3389,'prediction_columns':96,'header_ids_finite_checked':True,'sha256':'18375c45570c99df4d5c7f0b07591eb0f669a224b2edd19294597a46c0a93fe5'},
      'split':{'seed':20261226,'fit':len(tr),'validation':len(va),'historical_holdout':len(ho)},
      'memory_selected_epoch':ep,'memory_seed':20261229,'memory_training_stride':4,'memory_input_features':665,
      'memory_full_epochs':max(1,round(ep*ratio)),'memory_full_milestones':[max(1,round(t*ratio)) for t in [30,50,70]],
      'compact_selected_epoch':int(cck['epoch']),'compact_full_epochs':max(1,round(int(cck['epoch'])*ratio)),'compact_full_milestones':[max(1,round(t*ratio)) for t in [30,50,70]],
      'compact_input_features':317,'long_linear_features':1265,'long_ridge_alpha':float(lp['alpha']),
      'ensemble_order':['window_residual','long_window_ridge','compact_long_window_residual'],'ensemble_weights':weights.tolist(),
      'comparisons':[{'model':name,'validation_mae':float(np.abs(pv-y[va]).mean()),'historical_holdout_mae':float(np.abs(ph-y[ho]).mean())} for name,pv,ph in zip(['window_residual','long_window_ridge','compact_long_window_residual','frozen_ensemble'],[memory_v,long_v,compact_v,vp],[memory_h,long_h,compact_h,hp])],
      'base_development_epoch':int(base['epoch']),'base_full_epoch':41,
      'full_refit_records':len(x),'ridge_alpha':100.,'huber_beta':.1,
      'selection':'lowest all-96-hour validation MAE; checkpoint fixed before historical holdout comparison',
      'holdout_scope':'fixed historical comparison, previously viewed; not a fresh blind test',
      'cascade_attempt':{'epochs_completed':cascade[-1]['epoch'],'best_epoch':cbest['epoch'],'best_validation_mae':cbest['validation_mae'],'status':'stopped after modest validation improvement; not used in final forecast'},
      'window_ridge_probe':probe['results'],'horizon_mae':[float(err[:,i:i+24].mean()) for i in range(0,96,24)],
      'sample_mae_median':float(np.median(err.mean(1))),'sample_mae_p95':float(np.quantile(err.mean(1),.95)),
      'environment':{'python':sys.version.split()[0],'numpy':np.__version__,'torch':torch.__version__,'device':'CPU','development_torch_threads':3},
      'external_data_used':False}
    sem=float(err.mean(1).std(ddof=1)/np.sqrt(len(ho)));metrics['historical_holdout_approx_95ci']=[hold-1.96*sem,hold+1.96*sem]
    np.savez_compressed(OUT/'_build/final_evaluation.npz',truth=y[ho],prediction=hp,holdout_ids=ho,validation_prediction=vp,memory=memory_h,long_ridge=long_h,compact=compact_h)
    (OUT/'最终实验指标.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf8')
    print('FROZEN FINAL SELECTION',json.dumps(metrics,ensure_ascii=False,indent=2),flush=True)

def submit():
    metrics=json.loads((OUT/'最终实验指标.json').read_text(encoding='utf8'));pars,net,base,ck=load_components()
    lp=dict(np.load(COMPACT_DEST/'long_ridge.npz'));cn=CompactNet();cn.load_state_dict(torch.load(COMPACT_DEST/'compact_net.pt',weights_only=True,map_location='cpu')['state_dict']);weights=metrics['ensemble_weights']
    def forecast(z):
        out=weights[0]*predict(z,pars,net,base)+weights[2]*compact_predict(z,lp,cn,base)
        if weights[1]>1e-8:
            parts=[]
            for start in range(0,len(z),96):
                zz=z[start:start+96];f=((long_features(zz).reshape(-1,LONG_D)-lp['mean'])/lp['std']).astype('float32');parts.append(state_predict(zz,base)+(f@lp['coef']+lp['intercept']).reshape(-1,96))
            out+=weights[1]*np.concatenate(parts)
        return out
    x=np.load(ROOT/'学生包/test_x.npy');pred=forecast(x)
    assert pred.shape==(3389,96) and np.isfinite(pred).all()
    probe=np.array([7,0,3]);p2=forecast(x[probe])
    maxdiff=float(np.max(np.abs(p2-pred[probe])));assert maxdiff<3e-5,maxdiff
    changed=x[:2].copy();changed[:,120:]+=0.2
    p3=forecast(changed);prefix=float(np.max(np.abs(p3[:,:48]-pred[:2,:48])));assert prefix<3e-5,prefix
    with (ROOT/'学生包/sample_submission.csv').open(encoding='utf-8-sig',newline='') as f:sample=list(csv.reader(f))
    dest=OUT/'student_submission_改进版.csv'
    with dest.open('w',encoding='utf8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(sample[0])
        for row,values in zip(sample[1:],pred):writer.writerow([row[0]]+[f'{v:.6f}' for v in values])
    with dest.open(encoding='utf8',newline='') as f:actual=list(csv.reader(f))
    values=np.array([r[1:] for r in actual[1:]],dtype=float)
    assert len(actual)==len(sample) and actual[0]==sample[0] and [r[0] for r in actual[1:]]==[r[0] for r in sample[1:]]
    assert values.shape==(3389,96) and np.isfinite(values).all()
    metrics['submission_checks']={'path':dest.name,'rows':3389,'prediction_columns':96,'finite_values':int(np.isfinite(values).sum()),'header_ids_match':True,'batch_reorder_max_difference':maxdiff,'causal_prefix_max_difference':prefix,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
    (OUT/'最终实验指标.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf8');print('FINAL SUBMISSION',metrics['submission_checks'],flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--select',action='store_true');ap.add_argument('--refit',action='store_true');ap.add_argument('--predict-only',action='store_true');ap.add_argument('--develop',action='store_true');a=ap.parse_args()
    if a.predict_only:submit();return
    if a.develop:
        if not (OUT/'_build/state_dev.pt').exists():subprocess.run([sys.executable,str(OUT/'optimize_state.py')],check=True)
        train(False,90)
        subprocess.run([sys.executable,str(OUT/'long_memory.py')],check=True)
        from compact_memory import train as develop_compact
        develop_compact(100)
    if a.select or a.develop:select()
    if a.refit or a.develop:
        cfg=json.loads((OUT/'最终实验指标.json').read_text(encoding='utf8'))
        train(True);compact_refit(cfg['compact_full_epochs'],cfg['compact_full_milestones']);submit()
    if not any([a.select,a.refit,a.develop]):ap.error('Choose --select, --refit, --predict-only or --develop.')

if __name__=='__main__':main()

