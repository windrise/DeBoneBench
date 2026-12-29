from pathlib import Path
from skimage.morphology import skeletonize
from scipy.ndimage import distance_transform_edt as edt
import cv2,numpy as np, json,sys
cv2.setNumThreads(1)
D=Path(__file__).resolve().parents[1]
B=D/'outputs'/'repair'
# Offline only. This program reads labels after the proposals have been finalized.
from sklearn.metrics import average_precision_score
from xca_io import MATCHED_WINDOWS
ap_values=[]
matched_ap=[]
if not B.exists():
    raise FileNotFoundError(B)

def read(p):
    y=cv2.imread(str(p),0)
    if y is None:raise FileNotFoundError(p)
    return y>0
for method in ['rpca','rpca_confirmed','rpca_tracked','rpca_combined','rpca_identity','rpca_consensus','median']:
    agg=[]; cases=[]; outside=0
    for p in sorted(B.glob('*/'+method+'.npz')):
        k=p.parent.name
        src=(D.parent/'datasets/RPCA_XCA_test')/k
        a=np.load(p);ids=a['frame_ids']
        links=json.loads(p.with_name(method+'_paths.json').read_text())
        valid=read((D/'outputs/masks')/(k+'_valid_fov.png'))
        before=a['before'];after=a['after'];add=a['added']
        assert not np.any(before&~after)
        assert np.array_equal(after,before|add)
        if method=='median':
            score_map=np.load(p.parent/'temporal.npz')['score']
        r=[]
        for j,i in enumerate(ids):
            y=read(src/f"vessel_{i+1}.png")
            if method=="median" and y[valid].any():
                ap_values.append(average_precision_score(y[valid],score_map[j][valid].astype(np.float32)))
                if k in MATCHED_WINDOWS and i in range(*MATCHED_WINDOWS[k]):
                    matched_ap.append(ap_values[-1])
            lab=cv2.connectedComponents(y.astype('uint8'),connectivity=8)[1]
            sk=skeletonize(y)&valid;thin=sk&(edt(y)<=2)
            gt=y&valid
            def score(pred):
                pred=pred&valid
                sp=skeletonize(pred)
                t=(pred&sk).sum()/max(1,sk.sum());p=(sp&gt).sum()/max(1,sp.sum())
                n=cv2.connectedComponents(pred.astype('uint8'))[0]-1
                return [2*(pred&gt).sum()/(pred.sum()+gt.sum()),2*t*p/max(1.e-8,t+p),t,(pred&thin).sum()/max(1,thin.sum()),n]
            l=links[str(i)]
            labels=[]
            near=cv2.dilate(y.astype(np.uint8),np.ones((3,3),np.uint8))>0
            for pair in l:
                a0=tuple(pair['start']);b0=tuple(pair['end']);idx=tuple(np.array(pair['pixels']).T)
                if not (valid[a0] and valid[b0] and valid[idx].all()):
                    outside+=1
                same=lab[a0]!=0 and lab[a0]==lab[b0]
                hit=float(y[idx].mean())
                labels.append([int(same and y[idx].all()),int(near[idx].all()),int(hit==0)])
                cases.append([k,int(i),pair['pixels'],hit,int(same),int(near[idx].all()),pair['confidence'],pair['motion']])
            r.append([i,len(l),int(add[j].sum()),int((add[j]&y).sum()),*np.array(labels,dtype=int).reshape(-1,3).sum(0),*score(before[j]),*score(after[j])])
        agg+=r
        v=np.array(r,dtype=float)
        print(method,k,len(v),v[:,1:7].sum(0).astype(int),np.round(v[:,12:].mean(0)-v[:,7:12].mean(0),5),flush=True)
    if not agg:
        print(method,'no predictions')
        continue
    v=np.array(agg,dtype=float)
    print(method,'links outside valid FOV',outside)
    print(method,'ALL',len(v),v[:,1:7].sum(0).astype(int),int((v[:,1]>0).sum()),flush=True)
    print('F1 clDice center thin components',np.round(v[:,7:].mean(0),6),flush=True)
    print('cldice +/-',int((v[:,13]>v[:,8]).sum()),int((v[:,13]<v[:,8]).sum()))
    (B/(method+'_eval.json')).write_text(json.dumps(cases))
if matched_ap:print('Temporal matched AP',len(matched_ap),float(np.mean(matched_ap)))
if ap_values:print('Temporal mean AP',len(ap_values),float(np.mean(ap_values)))
print('DONE',flush=True)
