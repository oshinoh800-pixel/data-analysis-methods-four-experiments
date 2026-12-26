"""Compare small-data classifiers on the fixed, original five folds."""
import os, sys, json, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'.packages'),str(ROOT/'.torch')]
os.environ['OMP_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['MKL_NUM_THREADS']='4'
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, accuracy_score
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA

y=pd.read_csv(ROOT/'train.csv').label.to_numpy()
d18=np.load(ROOT/'artifacts/resnet18_features.npz')
d50=np.load(ROOT/'artifacts/resnet50_features.npz')
r18=normalize(d18['train_tta']); r50=normalize(d50['train_tta'])
folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(r18,y))
results=[]
out=ROOT/'artifacts'/'optimization_search.csv'

def evaluate(name,x,model_type,C=1,weight=1,alpha=0,pca=0):
    pred=np.zeros(len(y),dtype=int)
    margin=np.zeros((len(y),10))
    fs=[]
    for tr,va in folds:
        xt=x[tr].copy(); xv=x[va].copy()
        if alpha:
            mu=xt.mean(0); sd=np.maximum(xt.std(0),1e-7)**alpha
            xt=(xt-mu)/sd; xv=(xv-mu)/sd
        if pca:
            pp=PCA(n_components=pca,random_state=42)
            xt=pp.fit_transform(xt); xv=pp.transform(xv)
        counts=np.bincount(y[tr],minlength=10)
        sw=(len(tr)/(10*counts[y[tr]]))**weight
        if model_type=='lr': m=LogisticRegression(C=C,max_iter=1500,solver='lbfgs')
        elif model_type=='svm': m=LinearSVC(C=C,dual=False,max_iter=10000)
        elif model_type=='lda': m=LinearDiscriminantAnalysis(solver='lsqr',shrinkage=C)
        if model_type=='lda': m.fit(xt,y[tr]); scores=m.predict_log_proba(xv)
        else: m.fit(xt,y[tr],sample_weight=sw); scores=m.decision_function(xv) if model_type=='svm' else m.predict_log_proba(xv)
        margin[va]=scores
        pred[va]=scores.argmax(1)
        fs.append(f1_score(y[va],pred[va],average='macro',zero_division=0))
    row={'name':name,'model':model_type,'C':C,'weight':weight,'alpha':alpha,'pca':pca,
         'macro_f1':f1_score(y,pred,average='macro'),'accuracy':accuracy_score(y,pred),
         'fold_mean':np.mean(fs),'fold_std':np.std(fs)}
    results.append(row)
    print(name,round(row['macro_f1'],5),flush=True)
    pd.DataFrame(results).sort_values('macro_f1',ascending=False).to_csv(out,index=False)
    np.savez_compressed(ROOT/'artifacts'/('opt_'+name.replace(' ','_')+'.npz'),oof=pred,scores=margin)

start=time.time()
for ratio in [0.5,1,2]:
    x=np.c_[r18*ratio,r50].astype('float64')
    for alpha in [0,0.5,1]:
        for weight in [0,0.5,1]:
            for C in ([1,10,100] if alpha==0 else [0.1,1]):
                name=f'fusion_r{ratio}_a{alpha}_w{weight}_C{C}'
                evaluate(name,x,'lr',C,weight,alpha)
print('seconds',time.time()-start,flush=True)

