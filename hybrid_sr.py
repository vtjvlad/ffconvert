#!/usr/bin/env python3
"""Adaptive hybrid upscaling, with optional external AI candidate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2 as cv
import numpy as np

def read(path):
    im = cv.imread(str(path), cv.IMREAD_COLOR)
    if im is None: raise ValueError(f'Cannot read {path}')
    return im.astype(np.float32)/255

def gray(im): return cv.cvtColor(im, cv.COLOR_BGR2GRAY)
def blur(a,s=1): return cv.GaussianBlur(a,(0,0),s)
def resize(im,size,method): return np.clip(cv.resize(im,size,interpolation=method),0,1)
def edge_candidate(im,size):
    # Structure-tensor-guided smoothing of a cubic reconstruction along contours.
    base=resize(im,size,cv.INTER_CUBIC); g=gray(base)
    gx=cv.Sobel(g,cv.CV_32F,1,0,ksize=3); gy=cv.Sobel(g,cv.CV_32F,0,1,ksize=3)
    angle=.5*np.arctan2(2*blur(gx*gy),blur(gx*gx)-blur(gy*gy))
    tx=-np.sin(angle); ty=np.cos(angle)
    y,x=np.indices(g.shape,dtype=np.float32)
    a=cv.remap(base,x+tx*.7,y+ty*.7,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
    b=cv.remap(base,x-tx*.7,y-ty*.7,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
    return np.clip(base+.25*(base-blur(base,.8))+.15*(.5*(a+b)-base),0,1)

def run(src,scale,ai=None,protect=None):
    h,w=src.shape[:2]; size=(round(w*scale),round(h*scale))
    with ThreadPoolExecutor(max_workers=3) as ex:
        jobs=[ex.submit(resize,src,size,cv.INTER_CUBIC),ex.submit(resize,src,size,cv.INTER_LANCZOS4),ex.submit(edge_candidate,src,size)]
        cubic,lanczos,edge=[j.result() for j in jobs]
    g=gray(cubic); gx=cv.Sobel(g,cv.CV_32F,1,0,ksize=3)/8; gy=cv.Sobel(g,cv.CV_32F,0,1,ksize=3)/8
    strength=np.clip(blur(np.hypot(gx,gy))/.055,0,1)
    texture=np.clip(blur(abs(g-blur(g)))/.025,0,1)
    weights=[.10+.50*(1-strength)*(1-texture), .20+.25*texture, .10+.65*strength]
    candidates=[cubic,lanczos,edge]
    if ai is not None:
        if abs(ai.shape[1]/ai.shape[0]-w/h) > .01*w/h: raise ValueError('AI image aspect ratio mismatch')
        ai=resize(ai,size,cv.INTER_LANCZOS4)
        back=resize(ai,(w,h),cv.INTER_AREA)
        err=resize(blur(np.mean(abs(back-src),axis=2)),size,cv.INTER_LINEAR)
        deviation=blur(np.mean(abs(ai-cubic),axis=2))
        weights.append(.7*texture*np.exp(-err/.035-deviation/.12)); candidates.append(ai)
    if protect is not None:
        if protect.shape != (h,w): raise ValueError('Mask must have source dimensions')
        p=blur(resize(protect,size,cv.INTER_LINEAR),2)
        for i in range(1,len(weights)): weights[i]*=1-p
        weights[0]+=p
    # Normalize smoothed local weights to prevent visible seams.
    weights=[blur(a,1.2) for a in weights]; total=np.maximum(sum(weights),1e-6)
    out=np.zeros_like(cubic)
    for im,weight in zip(candidates,weights): out+=im*(weight/total)[...,None]
    return np.clip(out,0,1)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('input'); p.add_argument('output'); p.add_argument('--scale',type=float,default=2); p.add_argument('--ai',help='Aligned externally upscaled AI image'); p.add_argument('--protect-mask',help='Source-size grayscale mask: white protects with cubic'); p.add_argument('--max-megapixels',type=float,default=24); a=p.parse_args()
    try:
        if not np.isfinite(a.scale) or not 1<=a.scale<=8: raise ValueError('Scale must be between 1 and 8')
        src=read(a.input); h,w=src.shape[:2]
        if round(h*a.scale)*round(w*a.scale)>a.max_megapixels*1e6: raise ValueError('Output exceeds megapixel limit; increase --max-megapixels only with sufficient RAM')
        mask=None
        if a.protect_mask:
            mask=cv.imread(a.protect_mask,cv.IMREAD_GRAYSCALE)
            if mask is None: raise ValueError('Cannot read mask')
            mask=mask.astype(np.float32)/255
        out=run(src,a.scale,read(a.ai) if a.ai else None,mask)
        Path(a.output).parent.mkdir(parents=True,exist_ok=True)
        if not cv.imwrite(a.output,np.round(out*255).astype(np.uint8)): raise ValueError('Cannot write output')
        print(f'Saved {a.output}: {out.shape[1]} x {out.shape[0]}')
    except (ValueError,cv.error) as e: p.exit(1,f'Error: {e}\n')
if __name__=='__main__': main()
