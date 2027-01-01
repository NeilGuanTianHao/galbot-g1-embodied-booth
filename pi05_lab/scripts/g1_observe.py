"""Read-only H264 / joint observer. Never imports a policy or reads policy output."""
import collections,json,os,re,sys,time,urllib.request,subprocess,math
from pathlib import Path
ROOT=Path("/data/pi05-g1/runtime")
SLOTS=('base','left','right')
NAMES=[f'left_arm_joint{i}' for i in range(1,8)]+['left_gripper_joint1']
def load(p):
    return json.loads(p.read_text()) if p.is_file() else {}
def save(p,b):
    t=p.with_suffix('.tmp')
    t.write_bytes(b if isinstance(b,bytes) else json.dumps(b,allow_nan=False).encode())
    t.replace(p)
def lease():
    d=load(ROOT/'lease.json')
    i=d.get('id','')
    if re.fullmatch('[0-9a-f]{32}',i) and 0<=time.time()-d['time']<3 and not (ROOT/i/'stop').exists():return i
def free():
    for kind in ('teleoperation','recordings','inference'):
        with urllib.request.urlopen("http://127.0.0.1:8000/api/"+kind+"/sessions",timeout=1.2) as res:
            v=json.load(res)
        if any(i.get('status') in ('starting','running','queued') for i in (v if isinstance(v,list) else v['items'])):raise ValueError("EBP busy")
    if subprocess.run(['pgrep','-f','[e]bp.scripts.ebp_inference'],stdout=subprocess.DEVNULL).returncode!=1:raise ValueError("EBP inference active")
def align(frames,states,after):
    if not all(frames.values()) or not states:return
    for t in reversed(frames['base']):
        if t<=after:break
        ts={k:min(c,key=lambda n:abs(n-t)) for k,c in frames.items()}
        jt=min(states,key=lambda n:abs(n-t))
        dc=max(abs(n-t) for n in ts.values())/1e6
        ds=abs(jt-t)/1e6
        if dc<=20 and ds<=12:return ts,jt,dc,ds
def observe(folder):
    import av,numpy as np,cv2
    from galbot_sdk.g1 import GalbotRobot,SensorType,SensorStatus
    cv2.setNumThreads(1)
    free()
    sensors=dict(base=SensorType.HEAD_LEFT_CAMERA,left=SensorType.LEFT_ARM_CAMERA,right=SensorType.RIGHT_ARM_CAMERA)
    seq=0
    packets={k:collections.deque(maxlen=24) for k in sensors}
    frames={k:{} for k in sensors}
    decoder={k:av.CodecContext.create('h264','r') for k in sensors}
    states={}
    for codec in decoder.values():codec.thread_count=1
    closing=False
    def rec(k,img):
        if closing:return
        if img['format']=='H264':
            packets[k].append((int(img['header']['timestamp_ns']),bytes(img['data']),time.monotonic()))
    if lease()!=folder.name:return
    callbacks={k:(lambda img,n=k:rec(n,img)) for k in sensors}
    r=GalbotRobot()
    active=[]
    if not r.init(set(sensors.values()),False):raise RuntimeError('SDK init failed')
    try:
        info=r.get_device_information()
        if info.get('model')!='G1':raise RuntimeError('unexpected robot model')
        if lease()!=folder.name:return
        for k,s in sensors.items():
            if r.subscribe_video_data(s,callbacks[k])!=SensorStatus.SUCCESS:raise RuntimeError('camera unavailable '+k)
            active.append(s)
        start=time.monotonic()
        last=start
        poll=start
        previous=0
        count=dict.fromkeys(SLOTS,0)
        while lease()==folder.name:
            now=time.monotonic()
            if now>poll:
                free();poll=now+2
            if now-last>(2.5 if seq else 12):raise RuntimeError('no fresh synchronized camera and joint data')
            if now-start>215 or seq>2400:raise RuntimeError('duration limit')
            vec={x.joint_name:x for x in r.get_joint_states(['left_arm','left_gripper','leg','head','right_arm'],[])}
            if all(n in vec for n in NAMES):
                clock=[vec[n].timestamp_ns for n in NAMES]
                if min(clock)>0 and max(clock)-min(clock)<=1000000:
                    pose={k:float(v.position) for k,v in vec.items()}
                    if not all(map(math.isfinite,pose.values())) or not 0<=pose[NAMES[-1]]<=.13:raise ValueError("invalid observation")
                    states[clock[0]]=(pose,now)
                    while len(states)>80:states.pop(next(iter(states)))
            for k,q in packets.items():
                for _ in range(len(q)):
                    ts,b,arrival=q.popleft()
                    pkt=av.Packet(b);pkt.pts=ts
                    try:decoded=decoder[k].decode(pkt)
                    except av.error.InvalidDataError:continue
                    for f in decoded:
                        if f.pts is None or f.pts<=0:continue
                        if f.width>2048 or f.height>1536:raise ValueError('camera resolution')
                        frames[k][f.pts]=(f,arrival)
                        count[k]+=1
                        while len(frames[k])>10:frames[k].pop(next(iter(frames[k])))
            match=align(frames,states,previous)
            if not match or now-last<.094:
                time.sleep(.004);continue
            ts,jt,dc,ds=match
            pose,st=states[jt]
            arrived=min([st]+[frames[k][ts[k]][1] for k in SLOTS])
            if time.monotonic()-arrived>.35:
                time.sleep(.004);continue
            if seq and any(ts[k]<=prev[k] for k in SLOTS):continue
            prev=ts
            previous=ts['base']
            thumbs=[]
            images={}
            for k,t in ts.items():
                f=frames[k][t][0]
                w,h=f.width,f.height
                ratio=min(224/w,224/h)
                x=f.reformat(width=round(w*ratio),height=round(h*ratio),format='rgb24').to_ndarray()
                if np.std(x)<1:raise RuntimeError('invalid image '+k)
                out=np.zeros((224,224,3),np.uint8)
                y0,x0=(224-len(x))//2,(224-x.shape[1])//2
                out[y0:y0+len(x),x0:x0+x.shape[1]]=x
                images[k]=out
                ratio=min(384/w,288/h)
                img=f.reformat(width=round(w*ratio),height=round(h*ratio),format='bgr24').to_ndarray()
                preview=np.zeros((288,384,3),np.uint8)
                y0,x0=(288-len(img))//2,(384-img.shape[1])//2
                preview[y0:y0+len(img),x0:x0+img.shape[1]]=img
                thumbs.append(preview)
            seq+=1
            ok,jpg=cv2.imencode('.jpg',np.hstack(thumbs),[cv2.IMWRITE_JPEG_QUALITY,83])
            if not ok:raise RuntimeError('encoding')
            meta=dict(frame=seq,device=info['model'],firmware=info.get('firmware_version'),time=time.time(),arrival=arrived,
                      clock=ts,joint_ns=jt,skew=dc,joint_skew=ds,pose=pose,state=[pose[n] for n in NAMES],decoded=count)
            save(folder/f'{seq}.jpg',jpg.tobytes())
            with (folder/'frames.jsonl').open('a') as log:print(json.dumps(meta,allow_nan=False),file=log)
            with (folder/'buffer.tmp').open('wb') as fp:np.savez(fp,meta=json.dumps(meta),**images)
            (folder/'buffer.tmp').replace(folder/'input.npz')
            save(folder/'frame.json',meta)
            last=time.monotonic()
    finally:
        closing=True
        print('closing subscriptions',len(active),flush=True)
        time.sleep(.09)
        try:
            for s in reversed(active):r.unsubscribe_video_data(s)
            time.sleep(.15)
            print('subscriptions closed',flush=True)
        finally:
            r.request_shutdown()
            r.wait_for_shutdown()
            r.destroy()
            print('SDK shutdown complete',flush=True)
def serve():
    last=None
    while True:
        i=lease()
        save(ROOT/'bridge.json',dict(time=time.time(),busy=bool(i)))
        if i and i!=last:
            last=i
            folder=ROOT/i
            with (folder/'observer.log').open('wb') as out:
                child=subprocess.Popen([sys.executable,'-X','faulthandler','-u',__file__,i],stdout=out,stderr=subprocess.STDOUT)
                until=time.monotonic()+220
                while child.poll() is None and lease()==i and time.monotonic()<until:time.sleep(.15)
                try:code=child.wait(timeout=7)
                except subprocess.TimeoutExpired:
                    save(folder/'failure.json',{'message':'SDK shutdown timeout'})
                    child.terminate()
                    try:code=child.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        code=child.wait()
            save(folder/'closed.json',dict(time=time.time(),code=code))
        time.sleep(.2)
if __name__=='__main__':
    if len(sys.argv)==1:serve()
    elif sys.argv[1]==lease():
        folder=ROOT/sys.argv[1]
        try:
            import ctypes
            if ctypes.CDLL(None).prctl(4,0,0,0,0)!=0:raise RuntimeError("cannot disable process dump")
            observe(folder)
        except Exception as e:
            save(folder/'failure.json',{'message':str(e)[:180]})
            raise
