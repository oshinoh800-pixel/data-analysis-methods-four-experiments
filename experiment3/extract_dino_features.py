"""Frozen official DINOv2 small image features, using only local task images."""
import os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'.packages'),str(ROOT/'.torch')]
os.environ['TORCH_HOME']=str(ROOT/'artifacts/weights')
os.environ['OMP_NUM_THREADS']='3';os.environ['MKL_NUM_THREADS']='3'
import torch,numpy as np,pandas as pd
from PIL import Image
from torchvision import transforms
torch.set_num_threads(3)
out=ROOT/'artifacts/dinov2_vits14_features.npz'
if out.exists():print('CACHED',out,flush=True);raise SystemExit
sys.path.insert(0,str(ROOT/'artifacts/dino_source'))
from dinov2.models.vision_transformer import vit_small
from dinov2.layers import NestedTensorBlock,MemEffAttention
from functools import partial
model=vit_small(patch_size=14,img_size=518,init_values=1.0,block_chunks=0)
weights=torch.hub.load_state_dict_from_url('https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth',map_location='cpu',check_hash=False)
model.load_state_dict(weights,strict=True);model.eval()
tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
result={};patch_result={}
for part,csv,folder in [('train','train.csv','train'),('test','sample_submission.csv','test')]:
    ims=[Image.open(ROOT/folder/(str(i)+'.png')).convert('RGB') for i in pd.read_csv(ROOT/csv).image_id]
    views=[];patch_views=[]
    for flip in [False,True]:
        arrays=[];patch_arrays=[];t=time.time()
        with torch.inference_mode():
            for j in range(0,len(ims),16):
                x=torch.stack([tf(im.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else im) for im in ims[j:j+16]])
                feat=model.forward_features(x)
                arrays.append(feat['x_norm_clstoken'].numpy())
                patch_arrays.append(torch.cat([feat['x_norm_clstoken'],feat['x_norm_patchtokens'].mean(1)],dim=1).numpy())
                if j%80==0:print('DINO',part,flip,j,'seconds',round(time.time()-t,1),flush=True)
        views.append(np.concatenate(arrays));patch_views.append(np.concatenate(patch_arrays))
    result[part]=views[0];result[part+'_tta']=(views[0]+views[1])/2
    patch_result[part]=patch_views[0];patch_result[part+'_tta']=(patch_views[0]+patch_views[1])/2
np.savez_compressed(out,**result);print('SAVED',out,flush=True)
np.savez_compressed(ROOT/'artifacts/dinov2patch_features.npz',**patch_result)

