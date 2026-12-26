"""Frozen ImageNet features; never reads external dataset labels."""
import os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'.packages'),str(ROOT/'.torch')]
os.environ['TORCH_HOME']=str(ROOT/'artifacts/weights')
os.environ['OMP_NUM_THREADS']='4';os.environ['MKL_NUM_THREADS']='4'
import numpy as np,pandas as pd
import torch,torchvision
from PIL import Image
from torchvision import models,transforms
torch.set_num_threads(4)
torch.manual_seed(42)
frames=[pd.read_csv(ROOT/'train.csv'),pd.read_csv(ROOT/'sample_submission.csv')]
images=[[Image.open(ROOT/folder/(str(i)+'.png')).convert('RGB') for i in frame.image_id] for folder,frame in zip(['train','test'],frames)]
tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
for name,builder,weights in [('efficientnet_b0',models.efficientnet_b0,models.EfficientNet_B0_Weights.DEFAULT),('convnext_tiny',models.convnext_tiny,models.ConvNeXt_Tiny_Weights.DEFAULT)]:
    output=ROOT/'artifacts'/f'{name}_features.npz'
    if output.exists():print('CACHED',name,flush=True);continue
    model=builder(weights=weights)
    if name=='convnext_tiny':model.classifier[2]=torch.nn.Identity()
    else:model.classifier=torch.nn.Identity()
    model.eval();result={}
    for part,ims in zip(['train','test'],images):
        views=[]
        for flip in [False,True]:
            values=[];start=time.time()
            with torch.inference_mode():
                for j in range(0,len(ims),16):
                    batch=torch.stack([tf(im.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else im) for im in ims[j:j+16]])
                    values.append(model(batch).numpy())
                    if j%80==0:print(name,part,flip,j,'seconds',round(time.time()-start,1),flush=True)
            views.append(np.concatenate(values))
        result[part]=views[0];result[part+'_tta']=(views[0]+views[1])/2
    np.savez_compressed(output,**result)
    print('SAVED',output,flush=True)

