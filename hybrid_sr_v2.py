#!/usr/bin/env python3
"""Hybrid SR 2.0: bounded-tile classical reconstruction, optional aligned AI."""
import argparse, json, math, os, time
from pathlib import Path
import cv2 as cv
import numpy as np

PRESETS={'fast':(.0,.0),'balanced':(.18,.35),'quality':(.25,.5),'portrait':(.10,.25),'texture':(.30,.55),'vfr':(.15,.4),'ai-hybrid':(.18,.35),'legacy':(.25,.0)}

def blur(x,s=1): return cv.GaussianBlur(x,(0,0),s)
def gray(x): return cv.cvtColor(x,cv.COLOR_BGR2GRAY)
def read(p):
    a=cv.imread(str(p),cv.IMREAD_UNCHANGED)
    if a is None or a.dtype not in (np.uint8,np.uint16): raise ValueError(f'Unsupported image: {p}')
    return a

def reconstruct(c,l,scale,preset,ai=None,mask=None):
    sharp,guard=PRESETS[preset]; g=gray(c)
    s=max(.8,min(3.,scale*.45))
    gx=cv.Sobel(g,cv.CV_32F,1,0)/8; gy=cv.Sobel(g,cv.CV_32F,0,1)/8
    strength=np.clip(blur(np.hypot(gx,gy),s)*scale/.11,0,1)
    texture=np.clip(blur(abs(g-blur(g,s)),s)/.025,0,1)
    if preset=='fast': out=c+(l-c)*.35
    else:
        angle=.5*np.arctan2(2*blur(gx*gy,s),blur(gx*gx,s)-blur(gy*gy,s))
        tx=-np.sin(angle); ty=np.cos(angle)
        y,x=np.indices(g.shape,dtype=np.float32)
        a=cv.remap(c,x+tx*.7,y+ty*.7,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
        b=cv.remap(c,x-tx*.7,y-ty*.7,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
        detail=c-blur(c,s)
        noise=blur(abs(g-blur(g,.7)),s)
        gain=sharp*(1-guard*np.clip(noise/.035,0,1))
        edge=np.clip(c+gain[...,None]*detail+.15*(.5*(a+b)-c),0,1)
        wc=blur(.1+.5*(1-strength)*(1-texture),s); wl=blur(.2+.25*texture,s); we=blur(.1+.65*strength,s)
        out=(c*wc[...,None]+l*wl[...,None]+edge*we[...,None])/(wc+wl+we)[...,None]
    if ai is not None:
        dev=blur(np.mean(abs(ai-c),axis=2),s)
        weight=(.55*texture*np.exp(-dev/.12))[...,None]
        out+=weight*(ai-out)
    if guard:
        kernel=np.ones((3,3),np.uint8)
        lo=cv.erode(c,kernel); hi=cv.dilate(c,kernel)
        out=out*(1-guard)+np.clip(out,lo-.008,hi+.008)*guard
    if mask is not None: out+=(c-out)*mask[...,None]
    return np.clip(out,0,1)

def legacy(src,size,ai=None,protect=None):
    def resize(im,sz,m): return np.clip(cv.resize(im,sz,interpolation=m),0,1)
    h,w=src.shape[:2]; c=resize(src,size,cv.INTER_CUBIC); l=resize(src,size,cv.INTER_LANCZOS4); g=gray(c)
    gx=cv.Sobel(g,cv.CV_32F,1,0); gy=cv.Sobel(g,cv.CV_32F,0,1)
    angle=.5*np.arctan2(2*blur(gx*gy),blur(gx*gx)-blur(gy*gy)); tx=-np.sin(angle); ty=np.cos(angle)
    y,x=np.indices(g.shape,dtype=np.float32)
    a=cv.remap(c,x+tx*.7,y+ty*.7,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101); b=cv.remap(c,x-tx*.7,y-ty*.7,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
    edge=np.clip(c+.25*(c-blur(c,.8))+.15*(.5*(a+b)-c),0,1)
    strength=np.clip(blur(np.hypot(gx/8,gy/8))/.055,0,1); texture=np.clip(blur(abs(g-blur(g)))/.025,0,1)
    weights=[.1+.5*(1-strength)*(1-texture),.2+.25*texture,.1+.65*strength]; candidates=[c,l,edge]
    if ai is not None:
        ai=resize(ai,size,cv.INTER_LANCZOS4); back=resize(ai,(w,h),cv.INTER_AREA); err=resize(blur(np.mean(abs(back-src),axis=2)),size,cv.INTER_LINEAR); dev=blur(np.mean(abs(ai-c),axis=2)); weights.append(.7*texture*np.exp(-err/.035-dev/.12)); candidates.append(ai)
    if protect is not None:
        p=blur(resize(protect,size,cv.INTER_LINEAR),2)
        for i in range(1,len(weights)): weights[i]*=1-p
        weights[0]+=p
    weights=[blur(v,1.2) for v in weights]; total=np.maximum(sum(weights),1e-6); out=np.zeros_like(c)
    for im,v in zip(candidates,weights): out+=im*(v/total)[...,None]
    return np.clip(out,0,1)

def process(inp,out,a):
    start=time.monotonic(); raw=read(inp); h,w=raw.shape[:2]; W,H=round(w*a.scale),round(h*a.scale)
    if W*H>a.max_megapixels*1e6: raise ValueError('Output exceeds megapixel limit')
    depth=16 if a.depth=='16' or (a.depth=='auto' and raw.dtype==np.uint16) else 8
    dtype=np.uint16 if depth==16 else np.uint8; peak=np.iinfo(dtype).max
    mono=raw.ndim==2; alpha=raw[:,:,3] if raw.ndim==3 and raw.shape[2]==4 else None
    src=(cv.cvtColor(raw,cv.COLOR_GRAY2BGR) if mono else raw[:,:,:3]).astype(np.float32)/np.iinfo(raw.dtype).max
    mask=None; ai=None
    if a.protect_mask:
        m=read(a.protect_mask); m=cv.cvtColor(m,cv.COLOR_BGR2GRAY) if m.ndim==3 else m
        if m.shape!=(h,w): raise ValueError('Mask must match source dimensions')
        mask=m.astype(np.float32)/np.iinfo(m.dtype).max
    if a.ai:
        ar=read(a.ai)
        if ar.ndim!=3 or ar.shape[2]<3 or abs(ar.shape[1]/ar.shape[0]/(w/h)-1)>.01: raise ValueError('AI candidate must be aligned color image with matching aspect ratio')
        ai=ar[:,:,:3].astype(np.float32)/np.iinfo(ar.dtype).max
    channels=1 if mono else 4 if alpha is not None else 3
    fixed=raw.nbytes+src.nbytes+W*H*channels*np.dtype(dtype).itemsize+(0 if ai is None else ai.nbytes)+(0 if mask is None else mask.nbytes)
    available=a.memory_limit*1048576-fixed
    if available<32*1048576: raise ValueError('Estimated memory budget too small')
    if a.preset=='legacy':
        if W*H*240>available: raise ValueError('Legacy full-frame mode exceeds estimated memory budget')
        result=np.rint(legacy(src,(W,H),ai,mask)*peak).astype(dtype)
    else:
        tile=min(a.tile_size or 1024,int(math.sqrt(available/300))-64,8192)
        if tile<64: raise ValueError('Memory budget too small for tiles')
        result=np.empty((H,W,3),dtype=dtype); halo=32
        def sample(im,x,y,method):
            ih,iw=im.shape[:2]; mx=(x+.5)*(iw/W)-.5; my=(y+.5)*(ih/H)-.5
            # Crop source ROI to avoid OpenCV remap full-image dimension limit.
            x0=max(0,int(mx.min())-5); y0=max(0,int(my.min())-5); x1=min(iw,int(mx.max())+7); y1=min(ih,int(my.max())+7)
            return cv.remap(im[y0:y1,x0:x1],(mx-x0).astype(np.float32),(my-y0).astype(np.float32),method,borderMode=cv.BORDER_REPLICATE)
        for y0 in range(0,H,tile):
            for x0 in range(0,W,tile):
                y1=min(H,y0+tile); x1=min(W,x0+tile); top=max(0,y0-halo); left=max(0,x0-halo)
                yy,xx=np.mgrid[top:min(H,y1+halo),left:min(W,x1+halo)].astype(np.float32)
                c=np.clip(sample(src,xx,yy,cv.INTER_CUBIC),0,1); l=np.clip(sample(src,xx,yy,cv.INTER_LANCZOS4),0,1)
                at=None if ai is None else np.clip(sample(ai,xx,yy,cv.INTER_LANCZOS4),0,1)
                mt=None if mask is None else blur(sample(mask,xx,yy,cv.INTER_LINEAR),2)
                r=reconstruct(c,l,a.scale,a.preset,at,mt)
                result[y0:y1,x0:x1]=np.rint(r[y0-top:y1-top,x0-left:x1-left]*peak).astype(dtype)
    if mono: result=cv.cvtColor(result,cv.COLOR_BGR2GRAY)
    elif alpha is not None:
        av=cv.resize(alpha.astype(np.float32)/np.iinfo(alpha.dtype).max,(W,H),interpolation=cv.INTER_LINEAR); result=np.dstack((result,np.rint(av*peak).astype(dtype)))
    out=Path(out); out.parent.mkdir(parents=True,exist_ok=True)
    if depth==16 and out.suffix.lower() not in ('.png','.tif','.tiff'): raise ValueError('16-bit output requires PNG or TIFF')
    tmp=out.with_name('.'+out.stem+'.tmp'+out.suffix)
    try:
        if not cv.imwrite(str(tmp),result): raise ValueError('Cannot write output')
        os.replace(tmp,out)
    finally:
        if tmp.exists(): tmp.unlink()
    report={'input':str(inp),'output':str(out),'width':W,'height':H,'depth':depth,'seconds':round(time.monotonic()-start,3),'backend':'cpu','preset':a.preset}
    if a.qc:
        b=result if result.ndim==2 else result[:,:,:3]; back=cv.resize(b,(w,h),interpolation=cv.INTER_AREA).astype(np.float32)/peak; ref=gray(src) if mono else src
        report['roundtrip_mae']=float(np.mean(abs(back-ref))); report['roundtrip_psnr']=float(-10*np.log10(max(1e-12,np.mean((back-ref)**2))))
    print(json.dumps(report,ensure_ascii=False),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('input'); p.add_argument('output'); p.add_argument('--scale',type=float,default=2); p.add_argument('--preset',choices=PRESETS,default='balanced'); p.add_argument('--backend',choices=['auto','cpu'],default='auto'); p.add_argument('--tile-size',default='auto'); p.add_argument('--memory-limit',type=int,default=2048,help='Estimated working memory budget in MiB'); p.add_argument('--max-megapixels',type=float,default=200); p.add_argument('--threads',type=int,default=0); p.add_argument('--depth',choices=['auto','8','16'],default='auto'); p.add_argument('--ai'); p.add_argument('--protect-mask'); p.add_argument('--batch',action='store_true'); p.add_argument('--qc',action='store_true'); a=p.parse_args()
    try:
        if not math.isfinite(a.scale) or not 1<=a.scale<=8: raise ValueError('Scale must be 1–8')
        if not math.isfinite(a.max_megapixels) or a.max_megapixels<=0 or a.memory_limit<=0 or a.threads<0: raise ValueError('Invalid resource limits')
        a.tile_size=0 if a.tile_size=='auto' else int(a.tile_size)
        if a.tile_size and a.tile_size<64: raise ValueError('Tile size must be >=64')
        cv.setNumThreads(a.threads or min(4,os.cpu_count() or 1))
        if a.batch:
            if a.ai or a.protect_mask: raise ValueError('Batch requires per-image masks/AI; use single-file mode')
            root=Path(a.input); dest=Path(a.output)
            if not root.is_dir() or root.resolve()==dest.resolve() or root.resolve() in dest.resolve().parents: raise ValueError('Use separate input and output directories')
            files=sorted(f for f in root.rglob('*') if f.suffix.lower() in {'.png','.jpg','.jpeg','.webp','.tif','.tiff','.bmp'} and f.is_file()); failures=0
            if not files: raise ValueError('No images found')
            for f in files:
                try: process(f,dest/f.relative_to(root).with_name(f.name+'.png'),a)
                except (ValueError,cv.error,OSError,MemoryError) as e: failures+=1; print(f'Error: {f}: {e}',file=__import__('sys').stderr)
            return int(bool(failures))
        if Path(a.input).resolve()==Path(a.output).resolve(): raise ValueError('Input and output must differ')
        process(a.input,a.output,a); return 0
    except (ValueError,cv.error,OSError,MemoryError) as e: p.exit(1,f'Error: {e}\n')
if __name__=='__main__': raise SystemExit(main())
