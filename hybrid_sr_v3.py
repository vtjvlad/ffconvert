#!/usr/bin/env python3
"""Hybrid-SR 3.0: local neural reconstruction over an unchanged Hybrid-SR v2.
Run with --help. Only --download-models enables network downloads.
"""
from __future__ import annotations
import argparse, gc, json, math, os, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
import cv2 as cv
import numpy as np

VERSION = '3.0.0'
DEFAULT_REGIONS = dict(face=35, skin=35, hair=60, clothing=75, contours=80, background=35, details=90)
LEVELS = {0:0., 1:.30, 2:.55, 3:.80, 4:1.}
ASSETS = {
    'real-esrgan': ('RealESRGAN_x4plus.pth', 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth'),
    'swinir': ('003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth', 'https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth'),
    'hat': ('Real_HAT_GAN_SRx4.pth', None),
}
EXTS = {'.png','.jpg','.jpeg','.tiff','.tif','.webp','.bmp'}


def read(path):
    x=cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if x is None or x.dtype not in (np.uint8,np.uint16) or (x.ndim==3 and x.shape[2] not in (3,4)):
        raise ValueError(f'Unsupported image: {path}')
    return x


def rgb_float(x):
    y=cv.cvtColor(x,cv.COLOR_GRAY2RGB) if x.ndim==2 else x[:,:,:3][:,:,::-1]
    return np.ascontiguousarray(y,dtype=np.float32)/np.iinfo(x.dtype).max


def gray(x): return cv.cvtColor(x,cv.COLOR_RGB2GRAY)
def blur(x,s): return cv.GaussianBlur(x,(0,0),s,borderType=cv.BORDER_REFLECT_101)
def quant(x,dtype): return np.rint(np.clip(x,0,1)*np.iinfo(dtype).max).astype(dtype)
def note(s): print(s,file=sys.stderr,flush=True)


def atomic_write(path,x):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.hsr-',suffix=path.suffix,dir=path.parent); os.close(fd)
    try:
        if not cv.imwrite(tmp,x): raise RuntimeError(f'Cannot write {path}')
        os.replace(tmp,path)
    finally: Path(tmp).unlink(missing_ok=True)


def model_paths(a):
    if a.weights: return [Path(p).expanduser() for p in a.weights]
    root=Path(a.model_dir).expanduser(); names=['real-esrgan','swinir'] if a.ai_model=='ensemble' else ['real-esrgan' if a.ai_model=='auto' else a.ai_model]
    paths=[]
    for name in names:
        filename,url=ASSETS[name]; p=root/filename
        if not p.is_file() and a.download_models and url:
            root.mkdir(parents=True,exist_ok=True); note(f'Downloading official weights: {name}')
            fd,tmp=tempfile.mkstemp(dir=root,prefix='.download-'); os.close(fd)
            try:
                urllib.request.urlretrieve(url,tmp); os.replace(tmp,p)
            finally: Path(tmp).unlink(missing_ok=True)
        if not p.is_file(): raise FileNotFoundError(f'Model missing: {p}. Use --weights or --download-models (HAT: manual weights).')
        paths.append(p)
    return paths


class Neural:
    def __init__(self,path,a):
        import torch
        self.torch=torch; self.path=Path(path); self.device=a.backend
        if self.device=='auto':
            self.device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        self.is_script=a.model_format=='torchscript'
        if self.is_script:
            self.model=torch.jit.load(str(path),map_location='cpu').eval().to(self.device)
            self.scale=a.native_scale
        else:
            from spandrel import ModelLoader, ImageModelDescriptor
            self.model=ModelLoader().load_from_file(str(path))
            if not isinstance(self.model,ImageModelDescriptor) or self.model.input_channels!=3 or self.model.output_channels!=3:
                raise ValueError(f'Expected RGB image model: {path}')
            self.scale=int(self.model.scale)
            if str(getattr(self.model,'tiling','')).upper().endswith('DISCOURAGED'):
                note(f'Warning: model {path.name} discourages tiling; inspect seams.')
            self.model.eval()
            self.model.to(self.device)
        if not 1<=self.scale<=8: raise ValueError('Unsupported native scale')
        note(f'Model {path.name}: native x{self.scale}, {self.device}, float32')

    def infer(self,x):
        t=self.torch
        inp=t.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).unsqueeze(0).to(self.device)
        with t.inference_mode(): out=self.model(inp)
        y=out.detach().float().cpu().numpy()[0].transpose(1,2,0)
        if y.shape!=(x.shape[0]*self.scale,x.shape[1]*self.scale,3) or not np.isfinite(y).all():
            raise ValueError(f'Unexpected AI output: {y.shape}')
        return np.ascontiguousarray(np.clip(y,0,1))


class Parser:
    def __init__(self,a):
        import torch
        from transformers import SegformerImageProcessor, AutoModelForSemanticSegmentation
        name=a.seg_model; kw=dict(local_files_only=not a.download_models,trust_remote_code=False)
        self.processor=SegformerImageProcessor.from_pretrained(name,local_files_only=kw['local_files_only'])
        self.model=AutoModelForSemanticSegmentation.from_pretrained(name,**kw).eval()
        self.torch=torch
    def masks(self,src):
        from PIL import Image
        t=self.torch
        with t.inference_mode():
            inputs=self.processor(images=Image.fromarray(quant(src,np.uint8)),return_tensors='pt')
            logits=self.model(**inputs).logits
            # Upsample only the compact label map, not 18 full-size logit planes.
            labels=logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
            labels=cv.resize(labels,(src.shape[1],src.shape[0]),interpolation=cv.INTER_NEAREST)
        groups={}
        for i,name in self.model.config.id2label.items():
            n=name.lower().replace('_','-')
            if n in ('face','sunglasses'): k='face'
            elif n=='hair': k='hair'
            elif n in ('left-arm','right-arm','left-leg','right-leg','skin'): k='skin'
            elif n in ('background','bg'): k='background'
            elif n in ('hat','upper-clothes','skirt','pants','dress','belt','left-shoe','right-shoe','bag','scarf'): k='clothing'
            else: continue
            groups.setdefault(k,[]).append(int(i))
        return {k: np.isin(labels,v).astype(np.float32) for k,v in groups.items()}


def aligned_neighbors(src,paths):
    """Experimental single-reference optical-flow fusion; reject inconsistent pixels."""
    if not paths:return src
    h,w=src.shape[:2]; g=gray(src); ref=quant(g,np.uint8)
    yy,xx=np.mgrid[:h,:w].astype(np.float32); acc=src.copy(); total=np.ones((h,w),np.float32)
    for p in paths:
        other=rgb_float(read(p))
        if other.shape!=src.shape: raise ValueError('Neighbor frame dimensions must match')
        ng=quant(gray(other),np.uint8)
        args=(None,.5,3,21,4,7,1.5,0)
        flow=cv.calcOpticalFlowFarneback(ref,ng,*args); rev=cv.calcOpticalFlowFarneback(ng,ref,*args)
        mx=xx+flow[:,:,0]; my=yy+flow[:,:,1]
        warp=lambda im: cv.remap(im,mx,my,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT)
        aligned=warp(other); error=np.mean(abs(aligned-src),axis=2)
        cycle=np.linalg.norm(flow+warp(rev),axis=2)
        valid=(mx>=1)&(mx<w-2)&(my>=1)&(my<h-2)&(cycle<.8)&(error<.045)
        weight=.25*valid*np.exp(-error/.025)
        acc+=aligned*weight[...,None]; total+=weight
    return acc/total[...,None]


def region_strength(src,a,parser):
    h,w=src.shape[:2]; cfg=DEFAULT_REGIONS.copy()
    if a.region_config:
        custom=json.loads(Path(a.region_config).read_text()); unknown=set(custom)-set(cfg)
        if unknown: raise ValueError(f'Unknown region keys: {unknown}')
        cfg.update(custom)
    for k,v in cfg.items():
        if not isinstance(v,(int,float)) or not 0<=v<=100: raise ValueError(f'Invalid strength: {k}')
    masks=parser.masks(src) if parser else {}
    if parser:
        g=gray(src)
        local=blur(abs(g-blur(g,1.)),1.)
        # Detail boost only inside confidently assigned hair/clothing regions.
        eligible=np.maximum(masks.get('hair',0),masks.get('clothing',0))
        masks['details']=np.clip(local/.04,0,1)*eligible
    if a.mask_dir:
        for k in cfg:
            p=Path(a.mask_dir)/f'{k}.png'
            if p.is_file():
                m=read(p); m=m if m.ndim==2 else cv.cvtColor(m[:,:,:3],cv.COLOR_BGR2GRAY)
                if m.shape!=(h,w): raise ValueError(f'Mask dimensions: {p}')
                masks[k]=m.astype(np.float32)/np.iinfo(m.dtype).max
    # Without semantic masks do not pretend that edges are recognized people.
    strength=np.full((h,w), min(cfg['face'],cfg['skin'],cfg['background'])/100,np.float32)
    for k in ('background','clothing','hair','details','contours','skin','face'):
        if k in masks:
            m=np.clip(blur(masks[k],1.5),0,1)
            strength+=(cfg[k]/100-strength)*m
    g=gray(src); gx=cv.Sobel(g,cv.CV_32F,1,0)/8; gy=cv.Sobel(g,cv.CV_32F,0,1)/8
    edge=np.clip(np.hypot(gx,gy)/.12,0,1)
    # Contours slider is a ceiling, not permission to move geometry.
    strength=np.minimum(strength,1-edge*(1-cfg['contours']/100))
    if a.protect_mask:
        m=read(a.protect_mask); m=m if m.ndim==2 else cv.cvtColor(m[:,:,:3],cv.COLOR_BGR2GRAY)
        if m.shape!=(h,w): raise ValueError('Protection mask must match source')
        strength*=1-np.clip(blur(m.astype(np.float32)/np.iinfo(m.dtype).max,1.5),0,1)
    return strength,sorted(masks)


def sample(im,xx,yy,method=cv.INTER_LINEAR):
    # Crop the remap input; OpenCV imposes a 32767-pixel dimension limit.
    h,w=im.shape[:2]; x0=max(0,int(xx.min())-5); y0=max(0,int(yy.min())-5)
    x1=min(w,int(xx.max())+7); y1=min(h,int(yy.max())+7)
    return cv.remap(im[y0:y1,x0:x1],(xx-x0).astype(np.float32),(yy-y0).astype(np.float32),method,borderMode=cv.BORDER_REPLICATE)


def reconstruct(src,base,models,strength,a):
    h,w=src.shape[:2]; H,W=base.shape[:2]; dtype=base.dtype
    tile=a.ai_tile; pad=a.ai_overlap; out=base.copy(); n=0; rejected=0
    for y in range(0,h,tile):
        for x in range(0,w,tile):
            y1=min(h,y+tile); x1=min(w,x+tile); top=max(0,y-pad); left=max(0,x-pad); bottom=min(h,y1+pad); right=min(w,x1+pad)
            # A single coordinate system across all tiles, including noninteger output scales.
            Y=round(y*H/h); X=round(x*W/w); Y1=round(y1*H/h); X1=round(x1*W/w)
            if X==X1 or Y==Y1: continue
            # Context for fusion filters; crop it out at write time.
            halo=min(12,max(0,pad-2)); T=max(0,Y-halo); L=max(0,X-halo); B=min(H,Y1+halo); R=min(W,X1+halo)
            yy,xx=np.mgrid[T:B,L:R].astype(np.float32)
            sx=(xx+.5)*w/W-.5; sy=(yy+.5)*h/H-.5
            b=base[T:B,L:R].astype(np.float32)/np.iinfo(dtype).max
            ref=src[top:bottom,left:right]; total=np.zeros_like(b); ws=np.zeros(b.shape[:2],np.float32)
            for model in models:
                ai=model.infer(ref); scale=model.scale
                back=cv.resize(ai,(ref.shape[1],ref.shape[0]),interpolation=cv.INTER_AREA)
                err=blur(np.mean(abs(back-ref),axis=2),1.)
                q=np.exp(-sample(err,sx-left,sy-top)/.045)
                cand=sample(ai,(sx-left+.5)*scale-.5,(sy-top+.5)*scale-.5,cv.INTER_CUBIC)
                # Preserve low frequency structure, add only bounded AI detail residual.
                diff=cand-b; residual=diff-blur(diff,max(.8,min(4.,a.scale*.55)))
                lowdev=np.mean(abs(blur(diff,max(1.,a.scale*.55))),axis=2)
                q*=np.exp(-lowdev/.055)
                total+=np.clip(residual,-.12,.12)*q[...,None]; ws+=q
            confidence=ws/max(1,len(models)); correction=total/np.maximum(ws[...,None],1e-6)
            weight=np.clip(sample(strength,sx,sy)*LEVELS[a.ai_level]*confidence,0,1)
            if a.strict_qc: weight*=np.clip((confidence-.25)/.5,0,1)
            # Locally suppress excessive residual near strong source edges.
            g=gray(b); grad=np.hypot(cv.Sobel(g,cv.CV_32F,1,0)/8,cv.Sobel(g,cv.CV_32F,0,1)/8)
            weight*=1-.65*np.clip(grad*a.scale/.12,0,1)
            f=np.clip(b+correction*weight[...,None],0,1)
            out[Y:Y1,X:X1]=quant(f[Y-T:Y1-T,X-L:X1-L],dtype)
            n+=1; rejected+=int(float(weight.mean())<.01)
    return out,n,rejected


def base_image(inp,raw,a,work):
    h,w=raw.shape[:2]; W,H=round(w*a.scale),round(h*a.scale)
    dtype=np.uint16 if a.depth=='16' or (a.depth=='auto' and raw.dtype==np.uint16) else np.uint8
    if a.base=='bicubic': return quant(cv.resize(rgb_float(raw),(W,H),interpolation=cv.INTER_CUBIC),dtype)
    v2=Path(a.v2_path).expanduser()
    if not v2.is_file(): raise FileNotFoundError(f'v2 not found: {v2}. Put hybrid_sr_v2.py beside v3, or use --v2-path /path/to/script, or explicitly --base bicubic.')
    tmp=work/'base.png'
    cmd=[sys.executable,str(v2),str(inp),str(tmp),'--scale',str(a.scale),'--preset',a.preset,'--memory-limit',str(a.memory_limit),'--max-megapixels',str(a.max_megapixels),'--depth',a.depth,'--threads',str(a.threads)]
    if a.protect_mask: cmd+=['--protect-mask',a.protect_mask]
    subprocess.run(cmd,check=True,stdout=sys.stderr)
    result=read(tmp)
    if result.shape[:2]!=(H,W): raise ValueError('v2 output dimensions do not match')
    return quant(rgb_float(result),dtype)


def metrics(im,src):
    h,w=src.shape[:2]; back=cv.resize(im,(w,h),interpolation=cv.INTER_AREA).astype(np.float32)/np.iinfo(im.dtype).max
    e=back-src; return dict(mae=float(np.mean(abs(e))),psnr=float(-10*np.log10(max(1e-12,np.mean(e*e)))))


def process(inp,destination,a,models,parser):
    start=time.monotonic(); raw=read(inp); src=rgb_float(raw); h,w=src.shape[:2]; H,W=round(h*a.scale),round(w*a.scale)
    if H*W>a.max_megapixels*1e6: raise ValueError('Output exceeds --max-megapixels')
    if max(h,w)>=32767 and a.neighbor: raise ValueError('Optical flow frame dimensions must be below 32767')
    bpp=2 if a.depth=='16' or (a.depth=='auto' and raw.dtype==np.uint16) else 1
    # Estimate host image buffers, not Torch activations or allocator peaks.
    est=H*W*(8*bpp+12)+h*w*48+(a.ai_tile+2*a.ai_overlap)**2*max(1,max((m.scale for m in models),default=1))**2*48
    if est>a.memory_limit*1048576: raise MemoryError(f'Estimated image buffers {est/1048576:.0f} MiB exceed limit; reduce tile/scale or increase budget (AI memory extra).')
    with tempfile.TemporaryDirectory(prefix='hsr3-') as tmp:
        base=base_image(inp,raw,a,Path(tmp))
    n=rejected=0; masks=[]; fallback=False
    if a.ai_level:
        strength,masks=region_strength(src,a,parser)
        if not masks: note('No semantic masks: conservative uniform strength used.')
        candidate_src=aligned_neighbors(src,a.neighbor)
        out,n,rejected=reconstruct(candidate_src,base,models,strength,a)
    else: out=base
    before=after=None
    if a.qc or a.strict_qc:
        before=metrics(base,src); after=metrics(out,src)
        if a.strict_qc and after['mae']>before['mae']+.002:
            note('Strict QC: global round-trip error increased, retaining baseline.'); out=base; fallback=True
    if raw.ndim==2: final=cv.cvtColor(out,cv.COLOR_RGB2GRAY)
    else:
        final=np.ascontiguousarray(out[:,:,::-1])
        if raw.shape[2]==4:
            alpha=cv.resize(raw[:,:,3],(W,H),interpolation=cv.INTER_LINEAR)
            if alpha.dtype!=out.dtype: alpha=quant(alpha.astype(np.float32)/np.iinfo(alpha.dtype).max,out.dtype)
            final=np.dstack((final,alpha))
    if final.dtype==np.uint16 and Path(destination).suffix.lower() not in ('.png','.tif','.tiff'): raise ValueError('16-bit output needs PNG or TIFF')
    atomic_write(destination,final)
    report=dict(version=VERSION,input=str(inp),output=str(destination),width=W,height=H,depth=int(final.dtype.itemsize*8),seconds=round(time.monotonic()-start,3),base=a.base,ai_level=a.ai_level,models=[dict(name=m.path.name,device=m.device,native_scale=m.scale) for m in models],semantic_masks=masks,tiles=n,low_confidence_tiles=rejected,qc_fallback=fallback,baseline_qc=before,candidate_qc=after,final_qc=before if fallback else after)
    print(json.dumps(report,ensure_ascii=False),flush=True)
    if a.report: atomic_json(Path(destination).with_suffix(Path(destination).suffix+'.json'),report)

def atomic_json(path,obj):
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.report-'); os.close(fd)
    try:
        Path(tmp).write_text(json.dumps(obj,ensure_ascii=False,indent=2)); os.replace(tmp,path)
    finally: Path(tmp).unlink(missing_ok=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input'); p.add_argument('output'); p.add_argument('--version',action='version',version=VERSION)
    p.add_argument('--scale',type=float,default=4); p.add_argument('--preset',choices=['fast','balanced','quality','portrait','texture','vfr','ai-hybrid','legacy'],default='quality')
    p.add_argument('--base',choices=['v2','bicubic'],default='v2'); p.add_argument('--v2-path',default=str(Path(__file__).with_name('hybrid_sr_v2.py')))
    p.add_argument('--ai-level',type=int,choices=range(5),default=3); p.add_argument('--ai-model',choices=['auto','real-esrgan','swinir','hat','ensemble'],default='auto'); p.add_argument('--weights',action='append',help='Trusted local weights; repeat to ensemble')
    p.add_argument('--model-format',choices=['spandrel','torchscript'],default='spandrel'); p.add_argument('--native-scale',type=int,default=4,help='TorchScript only'); p.add_argument('--model-dir',default='~/.cache/hybrid-sr/models'); p.add_argument('--download-models',action='store_true')
    p.add_argument('--backend',choices=['auto','cpu','mps','cuda'],default='auto'); p.add_argument('--ai-tile',type=int,default=128); p.add_argument('--ai-overlap',type=int,default=32)
    p.add_argument('--memory-limit',type=int,default=4096,help='Estimated host image buffer budget MiB; not hard limit'); p.add_argument('--max-megapixels',type=float,default=200); p.add_argument('--threads',type=int,default=4); p.add_argument('--depth',choices=['auto','8','16'],default='auto')
    p.add_argument('--semantic-fusion',action='store_true'); p.add_argument('--seg-model',default='mattmdjaga/segformer_b2_clothes'); p.add_argument('--region-config'); p.add_argument('--mask-dir'); p.add_argument('--protect-mask'); p.add_argument('--neighbor',action='append',default=[],help='Experimental aligned adjacent raw frame; repeat. Use only before geometry-changing retouch.')
    p.add_argument('--qc',action='store_true'); p.add_argument('--strict-qc',action='store_true'); p.add_argument('--report',action='store_true'); p.add_argument('--batch',action='store_true'); p.add_argument('--overwrite',action='store_true'); a=p.parse_args(argv)
    try:
        if not math.isfinite(a.scale) or not 1<=a.scale<=8 or not math.isfinite(a.max_megapixels) or a.max_megapixels<=0 or a.memory_limit<128 or a.threads<1 or not 32<=a.ai_tile<=1024 or not 16<=a.ai_overlap<=256: raise ValueError('Invalid scale, resource or tile settings')
        cv.setNumThreads(a.threads)
        inp=Path(a.input); out=Path(a.output)
        if a.batch:
            if not inp.is_dir() or inp.resolve()==out.resolve() or inp.resolve() in out.resolve().parents: raise ValueError('Separate input and output directories required')
            if a.mask_dir or a.protect_mask or a.neighbor: raise ValueError('Manual masks and neighbor frames require single-file mode')
            pairs=[(f,out/f.relative_to(inp).with_name(f.name+'.png')) for f in sorted(inp.rglob('*')) if f.is_file() and f.suffix.lower() in EXTS]
            if not pairs: raise ValueError('No images found')
        else: pairs=[(inp,out)]
        if a.base=='v2' and not Path(a.v2_path).expanduser().is_file(): raise FileNotFoundError('hybrid_sr_v2.py missing; use --v2-path or explicitly --base bicubic')
        models=[Neural(f,a) for f in model_paths(a)] if a.ai_level else []
        parser=Parser(a) if a.ai_level and a.semantic_fusion else None
        failures=0
        for src,dst in pairs:
            try:
                if src.resolve()==dst.resolve(): raise ValueError('Refusing to overwrite input')
                if dst.exists() and not a.overwrite: raise FileExistsError(f'{dst} exists; --overwrite to replace')
                process(src,dst,a,models,parser)
            except Exception as e:
                note(f'ERROR {src}: {e}'); failures+=1
            gc.collect()
        return int(bool(failures))
    except Exception as e: note(f'ERROR: {e}'); return 1

if __name__=='__main__': raise SystemExit(main())
