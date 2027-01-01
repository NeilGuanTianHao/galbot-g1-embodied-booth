"""Conservative motion-based alignment for review only, never change training timestamps."""
import numpy as np

def thumbnail(frame):
    import cv2
    p=frame.planes[0]
    if frame.format.name not in ("yuv420p","yuvj420p","nv12","yuv422p","yuv444p"):
        return frame.to_ndarray(format="gray",width=128,height=80)
    a=np.frombuffer(p,np.uint8,count=p.line_size*frame.height).reshape(frame.height,p.line_size)
    return cv2.resize(a[:,:frame.width],(128,80),interpolation=cv2.INTER_AREA)

def smooth(x,fps):
    from scipy.ndimage import gaussian_filter1d
    a=np.asarray(x,dtype=float).copy()
    a[0]=a[1]
    return gaussian_filter1d(np.clip(a,0,np.percentile(a,95)),max(1,fps*.133))

def score(a,b):
    x=a-a.mean()
    y=b-b.mean()
    return float(x@y/max(1e-10,np.linalg.norm(x)*np.linalg.norm(y)))

def fit(camera,reference,fps,limit):
    n=len(reference)
    margin=max(3,round(fps*.25))
    def correlation(shift):
        i=max(0,-shift)+margin
        j=n-max(0,shift)-margin
        return score(camera[i+shift:j+shift],reference[i:j])
    c=np.array([correlation(d) for d in range(-limit,limit+1)])
    return int(c.argmax())-limit,float(c.max()),float(c[limit])

def drift(camera,ref,lag,fps):
    # Local residuals where there is informative motion. Keep the map monotone.
    n=len(ref)
    lo,hi=max(-lag,0),n-max(lag,0)
    width=round(.52*(hi-lo))
    anchors=[]
    for a in np.linspace(lo+5,hi-width-5,3,dtype=int):
        b=a+width
        radius=min(round(fps*1.25),width//4)
        if np.std(ref[a:b])<.35*np.std(ref): continue
        offsets=range(max(-a,lag-radius),min(n-b,lag+radius)+1)
        best=max(offsets,key=lambda k:score(camera[a+k:b+k],ref[a:b]))
        if score(camera[a+best:b+best],ref[a:b])<.65: continue
        if anchors:
            x,y=anchors[-1]
            step=round((a+width//2-x)*.32)
            best=max(y-step,min(y+step,best))
        anchors.append([int(a+width//2),int(best)])
    return anchors if len(anchors)>=2 else [[0,lag]]

def estimate(state,motion,fps):
    n=len(state)
    if n<max(100,fps*6) or len(motion)!=3: return None
    keys={k.rsplit(".",1)[-1]:k for k in motion}
    if set(keys)!={"head","left_hand","right_hand"}: return None
    speeds=[np.r_[0,np.linalg.norm(np.diff(state[:,j:j+3],axis=0),axis=1)] for j in (0,7)]
    speeds.sort(key=np.sum,reverse=True)
    if speeds[0].sum()<.02 or speeds[0].sum()<1.5*speeds[1].sum(): return None
    ref=smooth(speeds[0],fps)
    signals={k:smooth(x,fps) for k,x in motion.items()}
    head=keys["head"]
    limit=min(round(6*fps),int(.35*n))
    lag,peak,raw=fit(signals[head],ref,fps,limit)
    views={}
    votes=[]
    for side in ("left_hand","right_hand"):
        k=keys[side]
        shift,w,_=fit(signals[k],ref,fps,min(round(fps*.5),n//10))
        relative,strength,_=fit(signals[head],signals[k],fps,limit)
        if w>=.55 and strength>=.55 and abs(relative+shift-lag)<=fps*.65: votes.append(k)
        views[k]=[[0,shift if w>=.65 and abs(shift)<fps*.5 else 0]]
    confident=bool(votes and peak>=.6 and abs(lag)>=fps*.4 and abs(lag)<limit and peak-raw>=.15)
    views[head]=drift(signals[head],ref,lag,fps) if confident else [[0,0]]
    return dict(method="motion-v1",lag=lag,raw=round(raw,3),score=round(peak,3),
                apply=confident,views=views if confident else {},witnesses=votes)
