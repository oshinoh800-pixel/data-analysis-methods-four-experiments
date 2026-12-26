"""Reproducible long-tail image classification. Run from this directory."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'.packages'), str(ROOT/'.torch')]
os.environ['MPLCONFIGDIR'] = str(ROOT/'artifacts'/'mpl')
os.environ['TORCH_HOME'] = str(ROOT/'artifacts'/'weights')
import json, hashlib, time
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from skimage.feature import hog
import joblib

OUT=ROOT/'artifacts'; OUT.mkdir(exist_ok=True)
NAMES=['飞机','汽车','鸟','猫','鹿','狗','青蛙','马','船','卡车']
train=pd.read_csv(ROOT/'train.csv'); test=pd.read_csv(ROOT/'sample_submission.csv')
y=train.label.to_numpy()
def load(frame,folder):
    return np.stack([np.array(Image.open(ROOT/folder/(str(i)+'.png')).convert('RGB')) for i in frame.image_id])
A=load(train,'train'); B=load(test,'test')
assert A.shape==B.shape==(378,32,32,3)
assert not set(train.image_id)&set(test.image_id)
ha=[hashlib.sha256(a.tobytes()).hexdigest() for a in A]
hb=[hashlib.sha256(b.tobytes()).hexdigest() for b in B]
audit={'train_n':len(A),'test_n':len(B),'shape':list(A.shape[1:]),'class_counts':np.bincount(y).tolist(),
       'duplicate_train_pixels':len(ha)-len(set(ha)),'overlap_train_test_pixels':len(set(ha)&set(hb)),
       'duplicate_test_pixels':len(hb)-len(set(hb))}
(OUT/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
print('AUDIT',audit,flush=True)
features={'pixels':(A.reshape(378,-1)/255.,B.reshape(378,-1)/255.)}
def hand(images):
    return np.stack([np.r_[hog(im,orientations=9,pixels_per_cell=(4,4),cells_per_block=(2,2),channel_axis=2),
      np.array(Image.fromarray(im).resize((8,8))).ravel()/255.] for im in images])
features['hog']=(hand(A),hand(B))

if '--traditional-only' not in sys.argv:
    import torch
    import torchvision
    from torchvision.models import resnet18, ResNet18_Weights, resnet50, ResNet50_Weights
    from torchvision.transforms import Compose, Resize, ToTensor, Normalize
    torch.set_num_threads(4); torch.manual_seed(42)
    transform=Compose([Resize((224,224)),ToTensor(),Normalize([.485,.456,.406],[.229,.224,.225])])
    for name,builder,weights in [('resnet18',resnet18,ResNet18_Weights.IMAGENET1K_V1),('resnet50',resnet50,ResNet50_Weights.IMAGENET1K_V2)]:
        cache=OUT/(name+'_features.npz')
        if cache.exists():
            d=np.load(cache); features[name]=(d['train'],d['test']); features[name+'_tta']=(d['train_tta'],d['test_tta']); continue
        print('EXTRACT',name,flush=True)
        model=builder(weights=weights); model.fc=torch.nn.Identity(); model.eval()
        result=[]
        with torch.inference_mode():
            for images in [A,B]:
                views=[]
                for flip in [False,True]:
                    parts=[]
                    for start in range(0,len(images),16):
                        ims=images[start:start+16]
                        ts=torch.stack([transform(Image.fromarray(np.ascontiguousarray(im[:,::-1] if flip else im))) for im in ims])
                        parts.append(model(ts).numpy())
                    views.append(np.concatenate(parts))
                result.extend([views[0],(views[0]+views[1])/2])
        np.savez_compressed(cache,train=result[0],train_tta=result[1],test=result[2],test_tta=result[3])
        features[name]=(result[0],result[2]); features[name+'_tta']=(result[1],result[3])
        print('DONE',name,flush=True)

candidates=[]
def add(name,feat,kind,C=1,balanced=True): candidates.append((name,feat,kind,C,balanced))
add('V1 pixels RBF C1','pixels','rbf',1,False)
add('V2 HOG RGB balanced RBF C1','hog','rbf',1)
add('V2 HOG RGB balanced RBF C10','hog','rbf',10)
if 'resnet18' in features:
    for feat in ['resnet18','resnet18_tta','resnet50','resnet50_tta']:
        for C in [0.1,1,10]: add(feat+' balanced LR C'+str(C),feat,'lr',C)
    add('resnet50_tta LR unweighted C1','resnet50_tta','lr',1,False)
    for C in [1,10,100]: add('resnet50_tta balanced RBF C'+str(C),'resnet50_tta','rbf',C)
    for side in [0,1]:
        x1=Normalizer().fit_transform(features['resnet18_tta'][side]); x2=Normalizer().fit_transform(features['resnet50_tta'][side])
        if side==0: comb=x1,x2
        else: features['fusion']=(np.concatenate(comb,axis=1),np.concatenate([x1,x2],axis=1))
    for C in [0.1,1,10]: add('V5 fusion balanced LR C'+str(C),'fusion','lr',C)
    for C in [1,10,100]: add('V6 normalized fusion LR C'+str(C),'fusion','nlr',C)

def build(kind,C,balanced):
    weight='balanced' if balanced else None
    if kind=='nlr': return make_pipeline(Normalizer(),LogisticRegression(C=C,class_weight=weight,max_iter=3000,random_state=42))
    if kind=='lr': return make_pipeline(StandardScaler(),LogisticRegression(C=C,class_weight=weight,max_iter=3000,random_state=42))
    return make_pipeline(StandardScaler(),SVC(C=C,kernel='rbf',class_weight=weight))
folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(A,y))
foldid=np.empty(len(y),int)
for k,(_,va) in enumerate(folds): foldid[va]=k
pd.DataFrame({'image_id':train.image_id,'label':y,'fold':foldid}).to_csv(OUT/'folds.csv',index=False)
rows=[]; oofs={}
for name,feat,kind,C,balanced in candidates:
    X=features[feat][0]; pred=np.empty_like(y); scores=[]
    for tr,va in folds:
        model=build(kind,C,balanced); model.fit(X[tr],y[tr]); pred[va]=model.predict(X[va]); scores.append(f1_score(y[va],pred[va],average='macro',zero_division=0))
    row={'name':name,'feature':feat,'kind':kind,'C':C,'balanced':balanced,'macro_f1':f1_score(y,pred,average='macro'),
         'accuracy':accuracy_score(y,pred),'fold_mean':np.mean(scores),'fold_std':np.std(scores),'fold_scores':scores}
    rows.append(row); oofs[name]=pred
    print('RESULT',name,round(row['macro_f1'],4),round(row['accuracy'],4),flush=True)
    (OUT/'experiments.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
best=max(rows,key=lambda r:r['macro_f1']); pred=oofs[best['name']]
rep=classification_report(y,pred,output_dict=True,zero_division=0)
# Sensitivity check of selected configuration, not an independent test estimate.
repeat=[]
for seed in [2026,7]:
    yp=np.empty_like(y)
    for tr,va in StratifiedKFold(5,shuffle=True,random_state=seed).split(A,y):
        m=build(best['kind'],best['C'],best['balanced']); m.fit(features[best['feature']][0][tr],y[tr]); yp[va]=m.predict(features[best['feature']][0][va])
    repeat.append({'seed':seed,'macro_f1':f1_score(y,yp,average='macro'),'accuracy':accuracy_score(y,yp)})
model=build(best['kind'],best['C'],best['balanced']); model.fit(features[best['feature']][0],y)
final=model.predict(features[best['feature']][1]); submission=test.copy(); submission['label']=final.astype(int)
assert submission.image_id.equals(test.image_id) and submission.label.between(0,9).all() and len(submission)==378
submission.to_csv(ROOT/'submission.csv',index=False)
joblib.dump({'model':model,'config':best},OUT/'classifier.joblib')
pd.DataFrame({'image_id':train.image_id,'label':y,'prediction':pred,'fold':foldid}).to_csv(OUT/'oof_predictions.csv',index=False)
pd.DataFrame(rows).drop(columns='fold_scores').to_csv(OUT/'experiment_results.csv',index=False)
summary={'best':best,'repeat':repeat,'classification_report':rep,'confusion_matrix':confusion_matrix(y,pred).tolist(),'test_prediction_counts':np.bincount(final,minlength=10).tolist()}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print('BEST',best,'REPEATS',repeat,flush=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei']; plt.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(figsize=(8,3)); ax.bar(NAMES,np.bincount(y),color='#497ba5'); ax.set_ylabel('训练图片数量')
for i,n in enumerate(np.bincount(y)): ax.text(i,n+1,str(n),ha='center')
fig.tight_layout(); fig.savefig(OUT/'class_counts.png',dpi=170); plt.close(fig)
fig,ax=plt.subplots(figsize=(6,5)); cm=confusion_matrix(y,pred); ax.imshow(cm,cmap='Blues'); ax.set_xticks(range(10),NAMES,rotation=45); ax.set_yticks(range(10),NAMES); ax.set_xlabel('预测类别'); ax.set_ylabel('真实类别')
for i in range(10):
    for j in range(10): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black',fontsize=8)
fig.tight_layout(); fig.savefig(OUT/'confusion_matrix.png',dpi=170); plt.close(fig)

