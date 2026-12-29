#!/usr/bin/env python3
"""Hybrid-SR 4.0 — reconstruction first. Python 3.9+. Local inference."""
import argparse, json, math, os, subprocess, sys, tempfile, time
from pathlib import Path
import cv2 as cv
import numpy as np

MODELS={'real-esrgan':'RealESRGAN_x4plus.pth','swinir':'003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth'}
def log(s): print(s,file=sys.stderr,flush=True)
def read(p):
    x=cv.imread(str(p),cv.IMREAD_COLOR)
    if x is None: raise ValueError('Cannot read '+str(p))
    return cv.cvtColor(x,cv.COLOR_BGR2RGB)
def save(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    fd,t=tempfile.mkstemp(suffix=p.suffix,dir=p.parent); os.close(fd)
    try:
        opts=[cv.IMWRITE_JPEG_QUALITY,96] if p.suffix.lower() in ('.jpg','.jpeg') else [cv.IMWRITE_PNG_COMPRESSION,4] if p.suffix.lower()=='.png' else []
        if not cv.imwrite(t,cv.cvtColor(x,cv.COLOR_RGB2BGR),opts): raise RuntimeError('Write failed')
        os.replace(t,p)
    finally: Path(t).unlink(missing_ok=True)
def resize(x,w,h): return cv.resize(x,(w,h),interpolation=cv.INTER_AREA if w<x.shape[1] else cv.INTER_CUBIC)
def blur(x,s): return cv.GaussianBlur(x,(0,0),s)
def u8(x): return np.clip(np.rint(x),0,255).astype(np.uint8)
class Model:
    def __init__(self,p,a):
        import torch
        self.t=torch; self.name=Path(p).stem
        self.device=a.backend if a.backend!='auto' else ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
        if a.torchscript:
            self.m=torch.jit.load(str(p),map_location='cpu'); self.scale=a.native_scale
        else:
            from spandrel import ModelLoader,ImageModelDescriptor
            self.m=ModelLoader().load_from_file(str(p))
            if not isinstance(self.m,ImageModelDescriptor) or self.m.input_channels!=3 or self.m.output_channels!=3: raise ValueError('Expected RGB image model')
            self.scale=int(self.m.scale)
        self.m.eval(); self.m.to(self.device); log(f'{self.name}: {self.device}, native x{self.scale}')
    def run(self,x):
        t=self.t; h,w=x.shape[:2]
        z=t.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).float().div(255).unsqueeze(0).to(self.device)
        with t.inference_mode(): y=self.m(z).detach().float().cpu().numpy()[0].transpose(1,2,0)
        if y.shape!=(h*self.scale,w*self.scale,3) or not np.isfinite(y).all(): raise ValueError('Unexpected model output')
        return u8(y*255)

def infer(x,m,a):
    h,w=x.shape[:2]; s=m.scale; tile=a.tile; overlap=a.overlap
    # Overlapping predictions with feathered blending; output allocated once.
    stride=tile-2*overlap
    ys=list(range(0,h,stride)); xs=list(range(0,w,stride)); n=len(ys)*len(xs); start=time.monotonic()
    acc=np.zeros((h*s,w*s,3),np.float32); weights=np.zeros((h*s,w*s),np.float32)
    for i,(y,x0) in enumerate((y,x0) for y in ys for x0 in xs):
        t=max(0,y-overlap); l=max(0,x0-overlap); b=min(h,y+stride+overlap); r=min(w,x0+stride+overlap)
        pred=m.run(x[t:b,l:r]); ph,pw=pred.shape[:2]; wy=np.ones(ph,np.float32); wx=np.ones(pw,np.float32)
        k=min(overlap*s,ph); j=min(overlap*s,pw)
        if t>0: wy[:k]=np.linspace(.001,1,k)
        if b<h: wy[-k:]=np.minimum(wy[-k:],np.linspace(1,.001,k))
        if l>0: wx[:j]=np.linspace(.001,1,j)
        if r<w: wx[-j:]=np.minimum(wx[-j:],np.linspace(1,.001,j))
        weight=wy[:,None]*wx[None,:]; acc[t*s:b*s,l*s:r*s]+=pred*weight[...,None]; weights[t*s:b*s,l*s:r*s]+=weight
        elapsed=time.monotonic()-start; log(f'{m.name}: {i+1}/{n} {100*(i+1)/n:.1f}% ETA {elapsed*(n-i-1)/(i+1):.1f}s')
    for y in range(0,h*s,128): acc[y:y+128]/=np.maximum(weights[y:y+128,:,None],1e-6)
    return u8(acc)

def classic(a,src,W,H):
    if a.base=='bicubic': return resize(src,W,H)
    p=Path(a.v2_path)
    if not p.is_file(): raise FileNotFoundError(f'{p} missing; use --base bicubic explicitly')
    with tempfile.TemporaryDirectory() as d:
        out=Path(d)/'base.png'; subprocess.run([sys.executable,str(p),a.input,str(out),'--scale',str(a.scale),'--preset',a.preset,'--depth','8'],check=True)
        x=read(out)
    if x.shape[:2]!=(H,W): raise ValueError('Baseline dimensions mismatch')
    return x

def semantic(src,a):
    import torch
    from transformers import SegformerImageProcessor,AutoModelForSemanticSegmentation
    from PIL import Image
    name='mattmdjaga/segformer_b2_clothes'; kw={'local_files_only':not a.download_segmentation}
    proc=SegformerImageProcessor.from_pretrained(name,**kw); model=AutoModelForSemanticSegmentation.from_pretrained(name,**kw).eval()
    with torch.inference_mode(): labels=model(**proc(images=Image.fromarray(src),return_tensors='pt')).logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
    labels=cv.resize(labels,(src.shape[1],src.shape[0]),interpolation=cv.INTER_NEAREST)
    strength=np.full(labels.shape,.85,np.float32)
    for i,n in model.config.id2label.items():
        n=n.lower().replace('_','-'); strength[labels==int(i)]=.45 if n in ('face','sunglasses') else .65 if n in ('left-arm','right-arm','left-leg','right-leg') else .8 if n=='background' else .95
    return blur(strength,2)

def metrics(x,src):
    b=resize(x,src.shape[1],src.shape[0]).astype(np.float32)/255; e=b-src.astype(np.float32)/255
    return {'mae':float(np.mean(abs(e))),'psnr':float(-10*np.log10(max(1e-12,np.mean(e*e))))}

def fuse(candidates,base,src,a):
    H,W=base.shape[:2]; h,w=src.shape[:2]; scores=[]
    for x in candidates:
        small=resize(x,w,h).astype(np.float32)/255; ref=src.astype(np.float32)/255
        err=blur(np.mean(abs(small-ref),axis=2),1.5)
        # Local fidelity is a heuristic, not a perceptual quality ranking.
        scores.append(-err/.035)
    scores=np.stack(scores); weights=np.exp(scores-scores.max(0)); weights/=weights.sum(0)
    strength=semantic(src,a) if a.semantic_fusion else np.full((h,w),.85,np.float32)
    strength*=a.ai_strength
    if a.strict_qc:
        best=-scores.max(0)*.035; strength*=np.clip((.18-best)/.12,0,1)
    if a.protect_mask:
        mask=cv.imread(a.protect_mask,cv.IMREAD_GRAYSCALE)
        if mask is None or mask.shape!=(h,w): raise ValueError('Protection mask must match input dimensions')
        strength*=1-mask.astype(np.float32)/255
    strength=cv.resize(strength,(W,H),interpolation=cv.INTER_LINEAR)
    fullweights=[cv.resize(v,(W,H),interpolation=cv.INTER_LINEAR) for v in weights]; out=np.empty_like(base)
    for y in range(0,H,128):
        sl=slice(y,min(H,y+128)); neural=sum(x[sl].astype(np.float32)*v[sl,:,None] for x,v in zip(candidates,fullweights)); q=strength[sl,:,None]
        out[sl]=u8(neural*q+base[sl]*(1-q))
    return out,{'mean_ai_weight':float(strength.mean()),'model_mean_weights':[float(v.mean()) for v in weights]}

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('input'); p.add_argument('output'); p.add_argument('--scale',type=float,default=4); p.add_argument('--mode',choices=['classic','neural','hybrid','restore','maximum','compare'],default='hybrid'); p.add_argument('--ai-model',choices=['auto','real-esrgan','swinir','ensemble'],default='auto'); p.add_argument('--weights',action='append'); p.add_argument('--model-dir',default='~/.cache/hybrid-sr/models'); p.add_argument('--backend',choices=['auto','cpu','mps','cuda'],default='auto'); p.add_argument('--tile',type=int,default=192); p.add_argument('--overlap',type=int,default=24); p.add_argument('--base',choices=['v2','bicubic'],default='v2'); p.add_argument('--v2-path',default=str(Path(__file__).with_name('hybrid_sr_v2.py'))); p.add_argument('--preset',default='quality'); p.add_argument('--semantic-fusion',action='store_true'); p.add_argument('--download-segmentation',action='store_true'); p.add_argument('--strict-qc',action='store_true'); p.add_argument('--protect-mask'); p.add_argument('--ai-strength',type=float,default=1); p.add_argument('--restore-weights',help='Optional trusted RGB restoration model, native x1'); p.add_argument('--compare-dir'); p.add_argument('--report',action='store_true'); p.add_argument('--overwrite',action='store_true'); p.add_argument('--max-megapixels',type=float,default=100); p.add_argument('--torchscript',action='store_true'); p.add_argument('--native-scale',type=int,default=4); a=p.parse_args()
    start=time.monotonic(); dest=Path(a.output)
    if not 1<=a.scale<=8 or not 0<=a.ai_strength<=1 or not 8<=a.overlap<a.tile/2 or not 1<=a.native_scale<=8: raise ValueError('Invalid scale, tile or strength')
    if dest.resolve()==Path(a.input).resolve() or (dest.exists() and not a.overwrite): raise ValueError('Refusing to overwrite input/existing output')
    src=read(a.input); h,w=src.shape[:2]; W,H=round(w*a.scale),round(h*a.scale)
    if W*H>a.max_megapixels*1e6: raise ValueError('Output exceeds megapixel limit')
    diag=Path(a.compare_dir or str(dest.with_suffix(''))+'_compare') if a.mode=='compare' or a.compare_dir else None
    if diag and diag.exists() and any(diag.iterdir()) and not a.overwrite: raise ValueError('Comparison directory is not empty')
    if diag and dest.resolve().parent==diag.resolve(): raise ValueError('Keep final output outside comparison directory')
    if a.mode=='neural' and (a.protect_mask or a.semantic_fusion or a.strict_qc): raise ValueError('Use hybrid for protection/QC; neural is intentionally unmodified')
    if a.mode=='restore' and not a.restore_weights: raise ValueError('Restore mode requires --restore-weights (native x1)')
    base=classic(a,src,W,H) if a.mode!='neural' else None
    if diag and base is not None: save(diag/'01_classic.png',base)
    candidates=[]; names=[]; info={}; work=src
    if a.restore_weights and a.mode!='classic':
        m=Model(a.restore_weights,a)
        if m.scale!=1: raise ValueError('Restoration model must be native x1')
        work=infer(src,m,a); del m
        if diag: save(diag/'02_restored.png',work)
    if a.mode=='classic': out=base
    else:
        keys=['real-esrgan','swinir'] if a.ai_model=='ensemble' or (a.ai_model=='auto' and a.mode in ('maximum','compare')) else ['real-esrgan' if a.ai_model=='auto' else a.ai_model]
        paths=a.weights or [str(Path(a.model_dir).expanduser()/MODELS[k]) for k in keys]
        for i,path in enumerate(paths):
            if not Path(path).is_file(): raise FileNotFoundError(f'Missing weights: {path}')
            m=Model(path,a)
            if h*w*m.scale*m.scale>a.max_megapixels*1e6: raise ValueError('Native model output exceeds megapixel limit')
            x=resize(infer(work,m,a),W,H); names.append(m.name); candidates.append(x); del m
            if diag: save(diag/f'03_{i+1:02d}_{names[-1]}.png',x)
        if a.mode=='neural':
            if len(candidates)!=1: raise ValueError('Neural mode requires one model; use compare for multiple')
            out=candidates[0]
        else: out,info=fuse(candidates,base,src,a)
    save(dest,out)
    if diag: save(diag/'06_final.png',out)
    report={'version':'4.0.0','mode':a.mode,'seconds':round(time.monotonic()-start,2),'width':W,'height':H,'depth':8,'models':names,'baseline_qc':metrics(base,src) if base is not None else None,'model_qc':[metrics(x,src) for x in candidates],'final_qc':metrics(out,src),**info}
    print(json.dumps(report,indent=2),flush=True)
    if a.report: Path(str(dest)+'.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    try: main()
    except Exception as e: log(f'ERROR: {e}'); sys.exit(1)
