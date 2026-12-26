"""Reproduce the selected classifier and known-proportion assignment."""
import os,sys,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'.packages'),str(ROOT/'.torch')]
os.environ['OPENBLAS_NUM_THREADS']='4';os.environ['OMP_NUM_THREADS']='4';os.environ['MKL_NUM_THREADS']='4'
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import normalize
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,accuracy_score,classification_report,confusion_matrix
import joblib

OUT=ROOT/'artifacts'
train=pd.read_csv(ROOT/'train.csv'); template=pd.read_csv(ROOT/'sample_submission.csv')
y=train.label.to_numpy(); counts=np.bincount(y,minlength=10)
d18=np.load(OUT/'resnet18_features.npz');d50=np.load(OUT/'resnet50_features.npz')
X=np.c_[normalize(d18['train_tta'])*2,normalize(d50['train_tta'])].astype('float64')
T=np.c_[normalize(d18['test_tta'])*2,normalize(d50['test_tta'])].astype('float64')

def quotas(counts,n):
    expected=counts/counts.sum()*n
    q=np.floor(expected).astype(int)
    q[np.argsort(-(expected-q))[:n-q.sum()]]+=1
    return q

def assign(scores,q):
    slots=np.repeat(np.arange(10),q)
    assert len(slots)==len(scores)
    _,col=linear_sum_assignment(-scores[:,slots])
    return slots[col]

def model():return LogisticRegression(C=100,max_iter=1500,solver='lbfgs')

def validate(seed):
    folds=list(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y))
    raw=np.empty_like(y);pred=np.empty_like(y);foldid=np.empty_like(y)
    scores=np.empty((len(y),10));q_per_fold=[]
    for k,(tr,va) in enumerate(folds):
        m=model();m.fit(X[tr],y[tr],sample_weight=np.ones(len(tr)));s=m.predict_log_proba(X[va])
        q=quotas(np.bincount(y[tr],minlength=10),len(va))
        raw[va]=s.argmax(1);pred[va]=assign(s,q);scores[va]=s;foldid[va]=k
        q_per_fold.append(q.tolist())
    return {'seed':seed,'macro_f1':f1_score(y,pred,average='macro'),'accuracy':accuracy_score(y,pred),
            'raw_macro_f1':f1_score(y,raw,average='macro'),'raw_accuracy':accuracy_score(y,raw),
            'fold_scores':[f1_score(y[foldid==i],pred[foldid==i],average='macro',zero_division=0) for i in range(5)],
            'fold_quotas':q_per_fold},pred,raw,foldid,scores

checks=[]
for seed in [42,2026,7,31415,123]:
    result,pred,raw,foldid,scores=validate(seed)
    print('CHECK',result,flush=True)
    checks.append(result)
    if seed==42:
        cvpred=pred.copy();cvraw=raw.copy();cvfold=foldid.copy();cvscores=scores.copy()

m=model();m.fit(X,y,sample_weight=np.ones(len(y)));test_scores=m.predict_log_proba(T)
final=assign(test_scores,counts)
assert np.array_equal(np.bincount(final,minlength=10),counts)
if not (OUT/'submission_baseline.csv').exists():shutil.copy2(ROOT/'submission.csv',OUT/'submission_baseline.csv')
submission=template.copy();submission['label']=final.astype(int)
assert list(submission.columns)==['image_id','label'] and len(submission)==378
assert submission.image_id.equals(template.image_id)
assert submission.label.between(0,9).all()
submission.to_csv(ROOT/'submission.csv',index=False)
pd.DataFrame({'image_id':train.image_id,'label':y,'prediction':cvpred,'raw_prediction':cvraw,'fold':cvfold}).to_csv(OUT/'optimized_oof_predictions.csv',index=False)
np.savez_compressed(OUT/'optimized_scores.npz',oof=cvscores,test=test_scores)
joblib.dump({'model':m,'feature':'L2(resnet18_tta)*2 + L2(resnet50_tta)','C':100,'assignment_counts':counts},OUT/'optimized_classifier.joblib')
summary={'method':'Unweighted logistic regression C=100 on [2*L2(R18 TTA), L2(R50 TTA)]; global max-log-probability assignment',
         'cv_quota_rule':'largest-remainder estimates from fold-training counts; no validation labels',
         'test_quota_rule':'exact training counts because assignment states identical class proportions and equal dataset sizes',
         'checks':checks,'class_counts':counts.tolist(),
         'classification_report':classification_report(y,cvpred,output_dict=True,zero_division=0),
         'confusion_matrix':confusion_matrix(y,cvpred).tolist(),
         'test_prediction_counts':np.bincount(final,minlength=10).tolist(),
         'changed_test_predictions_vs_baseline':int((final!=pd.read_csv(OUT/'submission_baseline.csv').label.to_numpy()).sum())}
(OUT/'optimization_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
print('FINAL',checks[0]['macro_f1'],summary['changed_test_predictions_vs_baseline'],flush=True)

