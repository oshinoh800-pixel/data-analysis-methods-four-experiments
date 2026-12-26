"""Official CLIP weights and source; use only local assignment images and class names."""
import os,sys,time,urllib.request,hashlib,gzip,re,ast
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'.packages'),str(ROOT/'.torch')]
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='3'
OUT=ROOT/'artifacts/clip_vit_b32_features.npz'
if OUT.exists():print('CACHED',OUT,flush=True);raise SystemExit
source=ROOT/'artifacts/clip_source';source.mkdir(exist_ok=True)
base='https://raw.githubusercontent.com/openai/CLIP/main/'
for relative in ['clip/clip.py','clip/model.py','clip/bpe_simple_vocab_16e6.txt.gz','LICENSE']:
    path=source/Path(relative).name
    if not path.exists():
        print('SOURCE',relative,flush=True)
        with urllib.request.urlopen(base+relative,timeout=60) as r:path.write_bytes(r.read())
official=ast.parse((source/'clip.py').read_text(encoding='utf-8'))
models=next(ast.literal_eval(node.value) for node in official.body if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_MODELS' for t in node.targets))
url=models['ViT-B/32'];sha=url.split('/')[-2]
weights=ROOT/'artifacts/weights/hub/checkpoints/ViT-B-32.pt'
if not weights.exists() or hashlib.sha256(weights.read_bytes()).hexdigest()!=sha:
    partial=weights.with_suffix('.download');start=time.time();size=0;last=0
    with urllib.request.urlopen(url,timeout=60) as r,partial.open('wb') as f:
        while True:
            b=r.read(1024*1024)
            if not b:break
            f.write(b);size+=len(b)
            if size-last>32*1024*1024:print('WEIGHTS_MB',round(size/1024**2),'seconds',round(time.time()-start),flush=True);last=size
    assert hashlib.sha256(partial.read_bytes()).hexdigest()==sha
    partial.replace(weights)
print('WEIGHTS_VERIFIED',flush=True)
sys.path.insert(0,str(source))
import torch,numpy as np,pandas as pd
from PIL import Image
from torchvision import transforms
from model import build_model
class AsciiTokenizer:
    """CLIP byte BPE for the fixed ASCII prompts below; no Unicode repair is needed."""
    def __init__(self):
        bs=list(range(ord('!'),ord('~')+1))+list(range(ord('\u00a1'),ord('\u00ac')+1))+list(range(ord('\u00ae'),ord('\u00ff')+1))
        cs=bs[:];n=0
        for b in range(256):
            if b not in bs:bs.append(b);cs.append(256+n);n+=1
        self.byte_encoder=dict(zip(bs,map(chr,cs)))
        merges=gzip.open(source/'bpe_simple_vocab_16e6.txt.gz','rt',encoding='utf-8').read().split('\n')[1:49152-256-2+1]
        merges=[tuple(a.split()) for a in merges]
        vocab=list(self.byte_encoder.values());vocab += [v+'</w>' for v in vocab]
        vocab += [''.join(a) for a in merges]+['<|startoftext|>','<|endoftext|>']
        self.encoder=dict(zip(vocab,range(len(vocab))));self.ranks=dict(zip(merges,range(len(merges))));self.cache={}
    def bpe(self,token):
        if token in self.cache:return self.cache[token]
        word=tuple(token[:-1])+(token[-1]+'</w>',)
        while len(word)>1:
            pairs=set(zip(word,word[1:]));pair=min(pairs,key=lambda p:self.ranks.get(p,float('inf')))
            if pair not in self.ranks:break
            new=[];i=0
            while i<len(word):
                if i+1<len(word) and (word[i],word[i+1])==pair:new.append(word[i]+word[i+1]);i+=2
                else:new.append(word[i]);i+=1
            word=tuple(new)
        self.cache[token]=' '.join(word);return self.cache[token]
    def encode(self,text):
        assert text.isascii()
        tokens=re.findall(r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\sa-z0-9]+",text.lower())
        return [self.encoder[b] for token in tokens for b in self.bpe(''.join(self.byte_encoder[a] for a in token.encode('utf-8'))).split(' ')]
torch.set_num_threads(3)
jit=torch.jit.load(str(weights),map_location='cpu').eval()
model=build_model(jit.state_dict()).float().eval();del jit
tokenizer=AsciiTokenizer()
names=[['airplane','aeroplane'],['automobile','car'],['bird'],['cat'],['deer'],['dog'],['frog'],['horse'],['ship','boat'],['truck']]
prompts=['a photo of a {}.','a blurry photo of a {}.','a low resolution photo of a {}.','a photo of the {}.','a cropped photo of a {}.','a clear photo of a {}.','a small photo of a {}.','a photo of one {}.']
prototypes=[]
with torch.inference_mode():
    for aliases in names:
        texts=[p.format(n) for n in aliases for p in prompts]
        tokens=torch.zeros((len(texts),77),dtype=torch.long)
        for i,text in enumerate(texts):
            a=[tokenizer.encoder['<|startoftext|>']]+tokenizer.encode(text)+[tokenizer.encoder['<|endoftext|>']]
            tokens[i,:len(a)]=torch.tensor(a)
        z=model.encode_text(tokens);z=z/z.norm(dim=1,keepdim=True)
        z=z.mean(0);prototypes.append((z/z.norm()).numpy())
result={'text':np.stack(prototypes)}
tf=transforms.Compose([transforms.Resize(224,interpolation=transforms.InterpolationMode.BICUBIC),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))])
start=time.time()
for part,csv,folder in [('train','train.csv','train'),('test','sample_submission.csv','test')]:
    ims=[Image.open(ROOT/folder/(str(i)+'.png')).convert('RGB') for i in pd.read_csv(ROOT/csv).image_id]
    views=[]
    for flip in [False,True]:
        chunks=[]
        with torch.inference_mode():
            for j in range(0,len(ims),16):
                x=torch.stack([tf(im.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else im) for im in ims[j:j+16]])
                z=model.encode_image(x);chunks.append(z.numpy())
                if j%80==0:print('CLIP',part,flip,j,'seconds',round(time.time()-start),flush=True)
        views.append(np.concatenate(chunks))
    result[part]=views[0];result[part+'_tta']=(views[0]+views[1])/2
    result[part+'_similarity']=(result[part+'_tta']/np.linalg.norm(result[part+'_tta'],axis=1,keepdims=True))@result['text'].T
np.savez_compressed(OUT,**result)
print('SAVED',OUT,'seconds',round(time.time()-start),flush=True)

