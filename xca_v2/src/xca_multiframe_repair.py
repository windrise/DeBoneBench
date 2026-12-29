#!/usr/bin/env python3
"""Inference-only, training-free XCA processing. No annotations or blank frames.
Run python xca_multiframe_repair.py INPUT OUTPUT [--scores RPCA_CHUNK.npz].
INPUT contains ori_1.png, ori_2.png ... (512x512 dark-vessel grayscale).
Optional scores are *predicted* vessel_cont with zero-based frame_ids.
Offline (uses future frames). Output temporal.npz stores the signed difference,
detection score, valid field and shifts. median.npz and rpca.npz are proposals.
Use rpca_confirmed.npz for the stricter subset supported by adjacent frames.
For all three, before / added / after are boolean images indexed by frame_ids.
The original segmentation is never overwritten. Each paths.json uses [y,x]
coordinates. The method is exploratory: development used sequence 416 for
diagnostics, and a cross-check was added after examining aggregate errors.
No labels are read at inference. The optional S cutoff assumes 8-bit-scale
RPCA-UNet v2 scores, not probabilities. Do not apply to arbitrary score scales.
OUTPUT must be new. Dependencies: numpy scipy opencv-python-headless scikit-image.
For research use. Proposed bridges remain separate and reversible. No 3D
connectivity is inferred. Never interpret a bridge as a clinical finding.
"""
from pathlib import Path
import argparse,json
import cv2
import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from skimage.graph import route_through_array
cv2.setNumThreads(1)

def blur(a,s):
    return cv2.GaussianBlur(a,(0,0),s)

def read_series(path):
    pics=sorted(path.glob("ori_*.png"),key=lambda p:int(p.stem[4:]))
    if len(pics)<3 or [int(p.stem[4:]) for p in pics]!=list(range(1,len(pics)+1)):
        raise ValueError("Expected consecutive ori_1.png ... ori_N.png with N >= 3")
    frames=[cv2.imread(str(f),0) for f in pics]
    if any(f is None for f in frames):raise ValueError("Unreadable original frame")
    x=np.stack(frames)
    if x.shape[1:]!=(512,512):
        raise ValueError("Current spatial scales require 512x512 images")
    return x

def field(x):
    lo=x.min(0); hi=x.max(0)
    still=(hi-lo<=3)&((lo<7)|(hi>249))
    # Suppress only stationary black boxes, borders, and bright overlays.
    bad=cv2.dilate(still.astype("uint8"),np.ones((5,5),np.uint8))>0
    return ~bad

def ridge(im):
    a=im.astype(np.float32)
    out=np.zeros_like(a)
    for r in (3,6,10,16):
        smooth=blur(a,max(1,.23*r))
        pad=np.pad(smooth,r,mode="reflect")
        v=[]
        for ang in np.arange(8)*np.pi/8:
            y,x=np.rint([r*np.cos(ang),r*np.sin(ang)]).astype(int)
            left=pad[r-y:r-y+512,r-x:r-x+512]
            right=pad[r+y:r+y+512,r+x:r+x+512]
            v.append(np.minimum(left,right)-smooth)
        out=np.maximum(out,np.partition(np.stack(v),-3,axis=0)[-3:].mean(0))
    return out

def multiframe(x,valid):
    """Global shift with confidence fallback, robust registered median and local drift correction."""
    anchor=np.median(x,axis=0).astype(np.float32)
    taper=cv2.createHanningWindow((512,512),cv2.CV_32F)
    def feature(im):return (blur(im,2)-blur(im,12))*valid*taper
    def warp(im,dx,dy):
        mat=np.float32([[1,0,dx],[0,1,dy]])
        return cv2.warpAffine(im,mat,(512,512),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    ref=feature(anchor)
    coords=[];aligned=[]
    for a in x:
        z=a.astype(np.float32)
        (dx,dy),response=cv2.phaseCorrelate(ref,feature(z))
        if response<.16 or not np.isfinite(response+dx+dy) or max(abs(dx),abs(dy))>10:
            dx=dy=0.
        if abs(dx)+abs(dy)<.55:dx=dy=0.
        coords.append([dx,dy])
        aligned.append(warp(z,-dx,-dy))
    bg=np.median(np.stack(aligned),axis=0).astype(np.float32)
    del aligned
    raw=[]; spatial=[]; confidence=[]
    for img,(dx,dy) in zip(x,coords):
        d=warp(bg,dx,dy)-img
        line=ridge(img)
        noise=max(1.,1.4826*float(np.median(np.abs((d-blur(d,1))[valid]))))
        w=valid.astype(np.float32)/(1+(line/(3*noise))**2)
        drift=blur(d*w,16)/np.maximum(blur(w,16),1e-5)
        corrected=blur(d-drift,.85)
        raw.append(corrected)
        spatial.append(line)
        confidence.append(np.maximum(corrected,0)*(.35+.65*line/(line+2*noise)))
    return np.stack(raw),np.stack(spatial),np.stack(confidence),coords

def unit(d):
    return d/(np.linalg.norm(d)+1e-8)

def facing(sk,p,depth=5):
    prev=None;here=tuple(p)
    for _ in range(depth):
        y,x=here
        yy=max(0,y-1);xx=max(0,x-1)
        nb=np.argwhere(sk[yy:y+2,xx:x+2])+[yy,xx]
        choices=[tuple(v) for v in nb if tuple(v)!=here and tuple(v)!=prev]
        if len(choices)!=1:break
        prev,here=here,choices[0]
    return unit(p-np.array(here)) if prev is not None else np.zeros(2)

def neighbor_support(seq,idx):
    """Bring adjacent vessel scores to the current frame with local flow.
    Only used as evidence, never substituted for the current image."""
    center=seq[idx]
    y,x=np.indices(center.shape,dtype=np.float32)
    views=[]
    for j in [idx-1,idx+1]:
        if not (0<=j<len(seq)):continue
        a=(np.clip(center,0,1)*255).astype(np.uint8)
        b=(np.clip(seq[j],0,1)*255).astype(np.uint8)
        fl=cv2.calcOpticalFlowFarneback(a,b,None,.5,3,19,3,5,1.2,0)
        fw=cv2.remap(seq[j],x+fl[...,0],y+fl[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        mag=np.linalg.norm(fl,axis=2)
        views.append(np.where(mag<=22,fw,0))
    return np.mean(views,axis=0).astype(np.float32) if views else np.zeros_like(center)

def bridge(base,prob,motion,line,valid):
    """Only connect different existing components. Never delete a branch."""
    cc,lab,stats,_=cv2.connectedComponentsWithStats(base.astype(np.uint8),8)
    sk=skeletonize(base)
    deg=cv2.filter2D(sk.astype(np.uint8),cv2.CV_16S,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT)
    ends=sk&(deg==2)
    pts=np.argwhere(sk)
    extra=np.zeros_like(base)
    if len(pts)<2:return extra,[]
    kd=cKDTree(pts)
    weights=.45*np.minimum(prob,1)+.35*np.minimum(motion,1)+.20*np.minimum(line,1)
    directions={tuple(p):facing(sk,p) for p in np.argwhere(ends)}
    proposals=[]
    for p in np.argwhere(ends):
        src=lab[tuple(p)]
        if stats[src,cv2.CC_STAT_AREA]<5:continue
        u=directions[tuple(p)]
        seen=set()
        candidates=sorted(kd.query_ball_point(p,15),key=lambda j:np.sum((pts[j]-p)**2))
        for ind in candidates:
            q=pts[ind];target=lab[tuple(q)]
            if target==src or target in seen or stats[target,cv2.CC_STAT_AREA]<5:continue
            delta=q-p;length=np.linalg.norm(delta)
            if length<2:continue
            v=unit(delta); cos=float(u@v)
            if cos<.68:continue
            other=directions.get(tuple(q))
            if other is None and (length>9 or cos<.84):continue
            if other is not None and float(-other@v)<.54:continue
            seen.add(target)
            lo=np.maximum(np.minimum(p,q)-4,0); hi=np.minimum(np.maximum(p,q)+5,base.shape)
            region=np.s_[lo[0]:hi[0],lo[1]:hi[1]]
            yc,xc=np.indices(weights[region].shape)
            perp=np.abs((yc+lo[0]-p[0])*v[1]-(xc+lo[1]-p[1])*v[0])
            cost=.18+(1-weights[region])**2+.07*perp**2
            cost[~valid[region]]=999.
            path,_=route_through_array(cost,tuple(p-lo),tuple(q-lo),fully_connected=True,geometric=True)
            chain=np.asarray(path)+lo
            if np.linalg.norm(np.diff(chain,axis=0),axis=1).sum()>length*1.30:continue
            pathidx=tuple(chain.T)
            if not valid[pathidx].all():continue
            new=chain[~base[pathidx]]
            if not len(new):continue
            idx=tuple(new.T)
            e=weights[idx]; temporal=motion[idx]; local=prob[idx]; dark=line[idx]
            if e.mean()<.34 or temporal.mean()<.28:continue
            if np.mean(np.maximum(local,dark)>.18)<.60:continue
            if (e<.16).sum()>max(1,len(new)//5):continue
            if not ends[tuple(q)] and (e.mean()<.49 or temporal.mean()<.50):continue
            # Refuse to intersect or touch a third disconnected structure.
            around=lab[region]
            footprint=np.zeros(around.shape,np.uint8)
            footprint[tuple((new-lo).T)]=1
            labels=set(np.unique(around[cv2.dilate(footprint,np.ones((3,3),np.uint8))>0]))
            if labels-{0,src,target}:continue
            proposals.append((float(e.mean()+.10*cos-.012*length),int(src),int(target),p,q,new,float(temporal.mean())))
    roots=list(range(cc))
    def find(i):
        while roots[i]!=i:i=roots[i]
        return i
    picked=[];used=set();blocked=np.zeros_like(base)
    for score,a,b,p,q,new,t in sorted(proposals,key=lambda r:-r[0]):
        if find(a)==find(b) or tuple(p) in used or tuple(q) in used or blocked[tuple(new.T)].any():continue
        roots[find(a)]=find(b)
        used.update((tuple(p),tuple(q)))
        extra[tuple(new.T)]=True
        for y,x in new:blocked[max(0,y-1):y+2,max(0,x-1):x+2]=True
        picked.append(dict(start=p.tolist(),end=q.tolist(),pixels=new.tolist(),confidence=round(score,4),motion=round(t,4)))
    return extra,picked

def select_bridges(base,proposed,temporal):
    """A restricted second pass. No edits to original segments, including borders.
    Only add a short gap supported by background-corrected contrast and a large
    existing segment. Areas and distances below are for native 512x512 images.
    """
    added=np.zeros_like(base)
    keep=[]
    if not proposed:return added,keep
    _,labels,stats,_=cv2.connectedComponentsWithStats(base.astype(np.uint8),connectivity=8)
    areas=stats[:,cv2.CC_STAT_AREA]
    for link in proposed:
        pts=np.asarray([link['start'],link['end']]+link['pixels'])
        if pts.min()<16 or pts.max()>=496 or len(pts)>10:continue
        a,b=sorted(areas[labels[tuple(pts[:2].T)]])
        if a<10 or b<500:continue
        idx=tuple(pts[2:].T)
        # Independent of the network score, but not independent of the median baseline.
        contrast=temporal[idx]
        if np.mean(contrast)<.50 or np.mean(contrast>.20)<.75:continue
        added[idx]=True
        keep.append(dict(link,temporal_contrast=round(float(contrast.mean()),4)))
    return added,keep

def corroborate(base,links,prob,j):
    """Require an unbroken local path on an adjacent original prediction.
    Reject ambiguous forward/backward motion. Retain tentative links in a
    separate file for review. This is an offline operation, not a causal one.
    """
    confirmed=np.zeros_like(base)
    if not links:return confirmed,[]
    a=(np.clip(prob[j],0,1)*255).astype(np.uint8)
    views=[]
    for t in [j-1,j+1]:
        if t<0 or t>=len(prob):continue
        b=(np.clip(prob[t],0,1)*255).astype(np.uint8)
        def flow(src,dst):
            return cv2.calcOpticalFlowFarneback(src,dst,None,.5,3,19,3,5,1.2,0)
        fw=flow(a,b);bw=flow(b,a)
        yy,xx=np.indices(base.shape,dtype=np.float32)
        u=xx+fw[...,0];v=yy+fw[...,1]
        back=cv2.remap(bw,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        consistent=(np.linalg.norm(fw+back,axis=-1)<=1.5)&(np.linalg.norm(fw,axis=-1)<=22)
        views.append((t-j,fw,consistent))
    final=[]
    for link in links:
        pts=np.asarray([link['start'],*link['pixels'],link['end']])
        accepted=[]
        for shift,fw,consistent in views:
            idx=tuple(pts.T)
            if not consistent[idx].all():continue
            target=np.rint(pts+fw[idx][:,::-1]).astype(int)
            if target.min()<3 or target.max()>508:continue
            lo=target.min(0)-3;hi=target.max(0)+4
            roi=prob[j+shift][lo[0]:hi[0],lo[1]:hi[1]]>1
            trace=np.zeros_like(roi,dtype=np.uint8)
            # The corridor is only two pixels wide on either side of the mapped path.
            trace[tuple((target-lo).T)]=1
            corridor=cv2.dilate(trace,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0
            n,labels=cv2.connectedComponents((roi&corridor).astype(np.uint8),connectivity=8)
            for comp in range(1,n):
                aligned=cv2.dilate((labels==comp).astype(np.uint8),np.ones((3,3),np.uint8))
                if aligned[tuple((target-lo).T)].all():
                    accepted.append(shift)
                    break
        if accepted:
            confirmed[tuple(np.asarray(link['pixels']).T)]=True
            final.append(dict(link,confirmed_in_offsets=accepted))
    return confirmed,final

def run(seq_dir,out,scores=None,skip_baseline=False):
    out.mkdir(parents=True,exist_ok=False)
    x=read_series(seq_dir)
    valid=field(x)
    if not valid.any():raise ValueError('No usable field of view')
    raw,line,rank,offsets=multiframe(x,valid)
    scale=np.maximum(4.,np.percentile(rank[:,valid],99.7,axis=1)*.35)
    seqs={}
    if not skip_baseline:seqs['median']=(np.arange(len(x)),rank/scale[:,None,None])
    if scores:
        with np.load(scores,allow_pickle=False) as src:
            z=src['vessel_cont'].astype(np.float32)
            ids=src['frame_ids'] if 'frame_ids' in src else np.arange(len(z))
        if (not len(ids) or ids.ndim!=1 or ids.dtype.kind not in 'iu' or z.shape!=(len(ids),512,512)
                or not np.isfinite(z).all() or max(ids)>=len(x) or min(ids)<0
                or not np.all(np.diff(ids.astype(int))==1)):
            raise ValueError("Check frame IDs and sizes")
        # Historical, pre-set cutoff: 255-S < 200. Not calibrated on this test set.
        seqs['rpca']=(ids,z/55.)
    np.savez_compressed(out/'temporal.npz',signed_residual=raw.astype(np.float16),score=rank.astype(np.float16),
                         valid=valid,translation_xy=np.asarray(offsets))
    for name,(ids,prob) in seqs.items():
        prob=np.clip(prob,0,2).astype(np.float32)*valid
        before=prob>1
        paths={};added=[];verified_paths={};verified=[]
        for j,i in enumerate(ids):
            motion=neighbor_support(prob,j)
            spatial=np.clip(line[i]/max(5.,np.percentile(line[i][valid],96)),0,1)
            evidence=np.clip(.80*spatial+.20*np.clip(rank[i]/scale[i],0,1),0,1)
            extra,log=bridge(before[j],prob[j],motion,evidence,valid)
            extra,log=select_bridges(before[j],log,rank[i]/scale[i])
            paths[str(i)]=log
            added.append(extra)
            if name=="rpca":
                layer,kept=corroborate(before[j],log,prob,j)
                verified_paths[str(i)]=kept
                verified.append(layer)
        added=np.stack(added)
        assert not np.any(before&added)
        np.savez_compressed(out/(name+'.npz'),frame_ids=ids,before=before,added=added,after=before|added)
        (out/(name+'_paths.json')).write_text(json.dumps(paths,indent=1))
        if verified:
            retained=np.stack(verified)
            assert not np.any(retained&~added)
            np.savez_compressed(out/'rpca_confirmed.npz',frame_ids=ids,before=before,
                                added=retained,after=before|retained)
            (out/'rpca_confirmed_paths.json').write_text(json.dumps(verified_paths,indent=1))
            print(seq_dir.name,'confirmed',len(ids),sum(map(len,verified_paths.values())),int(retained.sum()),flush=True)
        print(seq_dir.name,name,len(ids),sum(map(len,paths.values())),int(added.sum()),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--scores',type=Path)
    opt=parser.parse_args()
    run(opt.input,opt.output,opt.scores)
