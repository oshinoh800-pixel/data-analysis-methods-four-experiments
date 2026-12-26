"""Supplementary reproducible experiment; does not overwrite historical files."""
from pathlib import Path
import os
import sys, json, time, platform, hashlib
import numpy as np
import pandas as pd
ROOT=Path(os.environ.get('COURSE_DATA_ROOT', Path(__file__).resolve().parent.parent))
sys.path.append(str(ROOT/'作业3/.packages'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
OUT=Path(__file__).parent
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False,'font.size':10})
SEED=42
SEX={'male':'male','m':'male','man':'male','female':'female','f':'female','woman':'female'}
EMB={'S':'S','SOUTHAMPTON':'S','C':'C','CHERBOURG':'C','Q':'Q','QUEENSTOWN':'Q'}
PC={'1':1,'2':2,'3':3,'FIRST':1,'SECOND':2,'THIRD':3}
def normalize(raw):
 d=raw.copy()
 d['Sex']=d.Sex.astype(str).str.strip().str.lower().map(SEX)
 d['Pclass']=d.Pclass.astype(str).str.strip().str.upper().map(PC)
 d['Embarked']=d.Embarked.astype(str).str.strip().str.upper().map(EMB)
 for c,hi in [('Age',100),('Fare',600),('SibSp',10),('Parch',10)]:
  d[c]=pd.to_numeric(d[c],errors='coerce');d.loc[~d[c].between(0,hi),c]=np.nan
 d['AgeMissing']=d.Age.isna().astype(int)
 return d
def fit_clean(raw):
 d=normalize(raw);params={'pc':d.Pclass.mode()[0],'sex':d.Sex.mode()[0],'emb':d.Embarked.mode()[0],'age':d.Age.median(),'fare':d.Fare.median()}
 d.Pclass=d.Pclass.fillna(params['pc']);d.Sex=d.Sex.fillna(params['sex'])
 params['age_group']=d.groupby(['Sex','Pclass']).Age.median().to_dict();params['fare_group']=d.groupby('Pclass').Fare.median().to_dict()
 return params
def clean(raw,pars):
 d=normalize(raw)
 for c,k in [('Pclass','pc'),('Sex','sex'),('Embarked','emb')]:d[c]=d[c].fillna(pars[k])
 d.Age=d.Age.fillna(pd.Series([pars['age_group'].get((s,p),pars['age']) for s,p in zip(d.Sex,d.Pclass)],index=d.index)).fillna(pars['age'])
 d.Fare=d.Fare.fillna(d.Pclass.map(pars['fare_group'])).fillna(pars['fare'])
 d.SibSp=d.SibSp.fillna(0);d.Parch=d.Parch.fillna(0)
 return d
def feat(d,v):
 f=d[['Pclass','Age','SibSp','Parch','Fare']].astype(float).copy()
 f['Sex_f']=(d.Sex=='female').astype(int);f['HasCabin']=d.Cabin.notna().astype(int)
 for x in 'SCQ':f['Emb_'+x]=(d.Embarked==x).astype(int)
 if v:
  fam=d.SibSp+d.Parch+1;f['FamilySize']=fam;f['IsAlone']=(fam==1).astype(int)
  for x in 'ABCDEFG':f['Deck_'+x]=(d.Cabin.astype(str).str[0]==x).astype(int)
  f['FarePerPerson']=d.Fare/fam;f['SexPclass']=f.Sex_f*d.Pclass;f['AgeMissing']=d.AgeMissing
 return f
def design(train,other,v):
 p=fit_clean(train);a=feat(clean(train,p),v);b=feat(clean(other,p),v)
 cols=['Pclass','Age','SibSp','Parch','Fare','FamilySize','FarePerPerson','SexPclass'];cols=[c for c in cols if c in a]
 mu=a[cols].mean();sd=a[cols].std().replace(0,1)
 a[cols]=(a[cols]-mu)/sd;b[cols]=(b[cols]-mu)/sd
 return np.column_stack([np.ones(len(a)),a.to_numpy()]),np.column_stack([np.ones(len(b)),b.to_numpy()])
def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-35,35)))
def loss(X,y,w):return float(np.mean(np.logaddexp(0,X@w)-y*(X@w)))
def fit(X,y,batch=32,lr=.05,l2=0,epochs=500):
 w=np.zeros(X.shape[1]);rng=np.random.default_rng(SEED);hist=[];start=time.perf_counter()
 for ep in range(epochs):
  ix=np.arange(len(X)) if batch>=len(X) else rng.permutation(len(X))
  for j in range(0,len(X),batch):
   ids=ix[j:j+batch];grad=X[ids].T@(sigmoid(X[ids]@w)-y[ids])/len(ids);grad[1:]+=l2*w[1:];w-=lr*grad
  hist.append({'epoch':ep+1,'seconds':time.perf_counter()-start,'bce':loss(X,y,w)})
 return w,hist
def main():
 raw=pd.read_csv(ROOT/'实验1/titanic_student_train_polluted.csv');te=pd.read_csv(ROOT/'实验1/titanic_student_test_polluted.csv')
 y=raw.Survived.to_numpy();tri,vai=train_test_split(np.arange(len(raw)),test_size=.2,stratify=y,random_state=SEED)
 a,b=design(raw.iloc[tri],raw.iloc[vai],0);res={'scope':'supplementary reproduction, not original classroom log','seed':SEED,'split':{'fit':len(tri),'validation':len(vai)},'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__},'gradient_comparison':[],'versions':[]}
 fig,axs=plt.subplots(1,2,figsize=(9.5,3.0))
 for name,batch in [('BGD',len(tri)),('SGD',1),('Mini-batch',32)]:
  w,h=fit(a,y[tri],batch=batch);r={'method':name,'batch':batch,'lr':.05,'epochs':500,'bce':h[-1]['bce'],'seconds':h[-1]['seconds'],'train_accuracy':float(((sigmoid(a@w)>=.5)==y[tri]).mean()),'validation_accuracy':float(((sigmoid(b@w)>=.5)==y[vai]).mean())};res['gradient_comparison'].append(r)
  axs[0].plot([q['epoch'] for q in h],[q['bce'] for q in h],label=name,lw=1.1);axs[1].plot([q['seconds'] for q in h],[q['bce'] for q in h],label=name,lw=1.1)
 for ax in axs:ax.set_ylabel('训练 BCE');ax.grid(alpha=.2);ax.legend(frameon=False)
 axs[0].set_xlabel('Epoch');axs[1].set_xlabel('实际训练时间 / 秒');fig.tight_layout();fig.savefig(OUT/'exp1_gradient.png',dpi=190);plt.close(fig)
 models=[]
 for name,v,l2 in [('V1 基础10维',0,0),('V2 扩展22维',1,0),('V3 扩展22维加L2',1,.01)]:
  a,b=design(raw.iloc[tri],raw.iloc[vai],v);w,h=fit(a,y[tri],l2=l2);p=sigmoid(b@w);r={'version':name,'variant':v,'l2':l2,'batch':32,'lr':.05,'epochs':500,'features':a.shape[1]-1,'validation_bce':loss(b,y[vai],w),'validation_accuracy':float(((p>=.5)==y[vai]).mean()),'train_accuracy':float(((sigmoid(a@w)>=.5)==y[tri]).mean())};res['versions'].append(r);models.append((r,w))
 selected=min(res['versions'],key=lambda x:(-x['validation_accuracy'],x['validation_bce']));res['selected_version']=selected['version']
 a,b=design(raw,te,selected['variant']);w,h=fit(a,y,l2=selected['l2']);pred=(sigmoid(b@w)>=.5).astype(int)
 np.savetxt(OUT/'实验一_补充复现实验预测.txt',pred,fmt='%d')
 gt=pd.read_csv(ROOT/'作业2/titanic_teacher_test_ground_truth.csv').Survived.to_numpy()
 res['selected_test_accuracy']=float((pred==gt).mean());res['selected_test_correct']=int((pred==gt).sum());res['test_evaluation_scope']='teacher labels supplied in experiment 2; retrospective evaluation after validation selection'
 old=np.loadtxt(ROOT/'实验1/submit.txt',dtype=int);res['historical_submission']={'rows':len(old),'test_accuracy_retrospective':float((old==gt).mean()),'correct':int((old==gt).sum()),'predicted_positive':int(old.sum()),'txt_csv_identical':(ROOT/'实验1/submit.txt').read_bytes()==(ROOT/'实验1/submit.csv').read_bytes(),'sha256':hashlib.sha256((ROOT/'实验1/submit.txt').read_bytes()).hexdigest()}
 res['raw_missing']={'train':raw.isna().sum().to_dict(),'test':te.isna().sum().to_dict()}
 res['invalid_after_normalization']={'train':normalize(raw).isna().sum().to_dict(),'test':normalize(te).isna().sum().to_dict()}
 cleaned=pd.read_csv(ROOT/'实验1/cleaned_train_same_format.csv');cte=pd.read_csv(ROOT/'实验1/cleaned_test_same_format.csv')
 res['historical_cleaned']={'train_rows':len(cleaned),'test_rows':len(cte),'missing_train':cleaned.isna().sum().to_dict(),'missing_test':cte.isna().sum().to_dict(),'changed_cells_train':{c:int((raw[c].fillna('<NA>').astype(str)!=cleaned[c].fillna('<NA>').astype(str)).sum()) for c in raw.columns if c in ['Pclass','Sex','Embarked']}}
 (OUT/'exp1_metrics.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(res,ensure_ascii=False,indent=2))
if __name__=='__main__':main()


