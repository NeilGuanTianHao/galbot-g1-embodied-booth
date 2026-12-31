"""Three synchronized cameras, one read-only SDK subscription, RAM only."""
import asyncio,collections,json,os,sys,time,struct,fcntl
from pathlib import Path
sys.path.insert(0,'/opt/pi05-g1/scripts')
from g1_observe import free,lease,load,ROOT,SLOTS
RAM=Path('/run/halo-video')
FRAME=RAM/'frame'
def priority():
    with open('/data/pi05-g1/logs/put-shadow.lock') as f:
        try:fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:return True
    return bool(lease() or load(ROOT/'bridge.json').get('busy'))

def pack(jpg,seq,skew,arrival):
    buf=RAM/'next'
    buf.write_bytes(struct.pack('!dIf',arrival,seq,skew)+jpg)
    buf.replace(FRAME)

def capture():
    import av,cv2,numpy as np
    from galbot_sdk.g1 import GalbotRobot,SensorType,SensorStatus
    cv2.setNumThreads(1)
    free()
    if priority():return
    sensors=[SensorType.HEAD_LEFT_CAMERA,SensorType.LEFT_ARM_CAMERA,SensorType.RIGHT_ARM_CAMERA]
    qs=[collections.deque(maxlen=24) for _ in sensors]
    frames=[{} for _ in sensors]
    codecs=[av.CodecContext.create('h264','r') for _ in sensors]
    for c in codecs:c.thread_count=1
    def on(i,img):
        if img['format']=='H264':
            qs[i].append((int(img['header']['timestamp_ns']),bytes(img['data']),time.monotonic()))
    callbacks=[lambda img,i=i:on(i,img) for i in range(3)]
    robot=GalbotRobot()
    if not robot.init(set(sensors),False):raise RuntimeError('init')
    active=[]
    try:
        if robot.get_device_information().get('model')!='G1':raise RuntimeError('unexpected device')
        for s,cb in zip(sensors,callbacks):
            if robot.subscribe_video_data(s,cb)!=SensorStatus.SUCCESS:raise RuntimeError('subscribe')
            active.append(s)
        last=time.monotonic()
        poll=guard=0
        prev=[0]*3
        seq=0
        while not (RAM/'stop').exists():
            now=time.monotonic()
            if now>=guard:
                if priority():return
                guard=now+.12
            if now>=poll:
                free()
                poll=now+2
            if now-last>(4 if seq else 14):raise RuntimeError("no synchronized frames")
            for i,q in enumerate(qs):
                for _ in range(len(q)):
                    stamp,data,arrival=q.popleft()
                    pkt=av.Packet(data)
                    pkt.pts=stamp
                    try:decoded=codecs[i].decode(pkt)
                    except av.error.InvalidDataError:continue
                    for f in decoded:
                        if f.pts and f.pts>prev[i] and f.width<=2048 and f.height<=1536:
                            frames[i][f.pts]=(f,arrival)
                        while len(frames[i])>10:frames[i].pop(next(iter(frames[i])))
            if now-last>=.064 and all(frames):
                for t in reversed(frames[0]):
                    if t<=prev[0]:break
                    keys=[min(fs,key=lambda x:abs(x-t)) for fs in frames]
                    skew=(max(keys)-min(keys))/1e6
                    if skew>20 or any(a<=b for a,b in zip(keys,prev)):continue
                    group=[fs[k] for fs,k in zip(frames,keys)]
                    arrival=min(g[1] for g in group)
                    if now-arrival>.4:continue
                    mosaic=np.zeros((480,1920,3),np.uint8)
                    for i,(f,_) in enumerate(group):
                        ratio=min(640/f.width,480/f.height)
                        w,h=round(f.width*ratio),round(f.height*ratio)
                        y,x=(480-h)//2,640*i+(640-w)//2
                        mosaic[y:y+h,x:x+w]=f.reformat(width=w,height=h,format='bgr24').to_ndarray()
                    ok,jpeg=cv2.imencode('.jpg',mosaic,[cv2.IMWRITE_JPEG_QUALITY,78])
                    if not ok:raise RuntimeError('encode')
                    seq+=1
                    pack(jpeg.tobytes(),seq,skew,arrival)
                    last=now
                    prev=keys
                    break
            time.sleep(.004)
    finally:
        for s in reversed(active):robot.unsubscribe_video_data(s)
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()
        print('subscriptions closed',flush=True)

if __name__=='__main__' and 'capture' in sys.argv:
    capture()
    sys.exit()

from fastapi import FastAPI,WebSocket,WebSocketDisconnect
from contextlib import asynccontextmanager
clients=set()
latest=None
status='waiting'
def observation():
    key=lease()
    if not key:return
    try:
        import cv2,numpy as np
        folder=ROOT/key
        meta=load(folder/"frame.json")
        clocks=list(meta["clock"].values())
        skew=(max(clocks)-min(clocks))/1e6
        age=time.monotonic()-meta["arrival"]
        if not (0<=age<.55 and skew<=20 and meta["device"]=="G1"):return
        seq=int(meta["frame"])
        jpg=cv2.imread(str(folder/f"{seq}.jpg"))
        if jpg is None or jpg.shape!=(288,1152,3):return
        ok,data=cv2.imencode(".jpg",cv2.resize(jpg,(1920,480)),[cv2.IMWRITE_JPEG_QUALITY,78])
        if ok:return struct.pack("!dIf",meta["arrival"],seq,skew)+data.tobytes()
    except (KeyError,ValueError,OSError,TypeError):return

async def supervise():
    global latest,status
    stop=RAM/'stop'
    while True:
        latest=None
        if not clients:
            status='waiting'
            await asyncio.sleep(.25)
            continue
        if priority():
            latest=await asyncio.to_thread(observation)
            status='live' if latest else 'priority'
            await asyncio.sleep(.06 if latest else .25)
            continue
        status='connecting'
        stop.unlink(missing_ok=True)
        FRAME.unlink(missing_ok=True)
        proc=await asyncio.create_subprocess_exec(sys.executable,__file__,'capture')
        try:
            while clients and proc.returncode is None and not priority():
                if FRAME.exists():
                    data=FRAME.read_bytes()
                    if time.monotonic()-struct.unpack_from('!d',data)[0]<.65:
                        latest=data
                        status='live'
                    else:latest,status=None,'stale'
                await asyncio.sleep(.024)
        finally:
            latest=None
            status='priority' if priority() else 'retry'
            stop.touch()
            try:await asyncio.wait_for(proc.wait(),8)
            except asyncio.TimeoutError:
                proc.terminate()
                try:await asyncio.wait_for(proc.wait(),3)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
            FRAME.unlink(missing_ok=True)
        await asyncio.sleep(2)

@asynccontextmanager
async def lifespan(app):
    task=asyncio.create_task(supervise())
    yield
    task.cancel()
    await asyncio.gather(task,return_exceptions=True)

app=FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None)
@app.websocket('/g1')
async def video(ws:WebSocket):
    if ws.headers.get('origin') not in {f'http://{h}:{p}' for h in ('localhost','127.0.0.1') for p in (8765,8766)}:
        await ws.close()
        return
    await ws.accept()
    clients.add(ws)
    seen=None
    try:
        while True:
            if await asyncio.wait_for(ws.receive_text(),5)!='next':break
            for _ in range(12):
                if not latest or latest[:12]!=seen:break
                await asyncio.sleep(.01)
            packet=latest
            if packet and packet[:12]!=seen and time.monotonic()-struct.unpack_from('!d',packet)[0]<.65:
                seen=packet[:12]
                await ws.send_bytes(packet[8:])
            else:
                await ws.send_text(status if status!='live' else 'wait')
    except (WebSocketDisconnect,asyncio.TimeoutError,RuntimeError):pass
    finally:clients.discard(ws)
if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=18104,ws_max_size=128,access_log=False)

