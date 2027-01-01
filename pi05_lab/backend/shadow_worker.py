"""Lifecycle for read-only sessions. Only the observer sees the wired network."""
from backend.core import *
from training.shadow import JOB
import statistics

ROOT=D/"runtime"
STEPS=(12788,8526,4263)
LIVE=SHADOW_LIVE

def valid(c,step):
    m=get(c,"models",JOB+"-"+str(step),True)
    cp=EX/JOB/"checkpoints"/str(step)
    return bool(step in STEPS and m and m["job"]==JOB and m["mode"]=="full" and not m["fixture"] and
                not m["archived"] and m["path"]==str(cp) and (cp/"params").is_dir() and
                (cp/"assets/g1/norm_stats.json").is_file())

def available(index):
    bridge=read(ROOT/"bridge.json",{})
    need(0<=now()-bridge.get("time",0)<3 and not bridge["busy"],"采集服务忙或尚未就绪")
    card=next((x for x in gpu() if x["index"]==index),None)
    need(card and not card["processes"] and card["free"]>=30000 and card["util"]<10,"所选 GPU 忙或可用显存不足 30,000 MiB")
    need(psutil.virtual_memory().available>24*2**30,"可用内存不足 24 GiB")
    need(shutil.disk_usage(ROOT).free>5*2**30,"观测盘剩余不足 5 GiB")
    return card

def records(p):
    if p.is_file():
        with p.open() as f:
            for line in f:
                if line.endswith("\n"):yield json.loads(line)

def indexed(path):
    with path.open('rb') as stream:
        while True:
            offset=stream.tell()
            line=stream.readline()
            if not line.endswith(b'\n'):break
            yield offset,json.loads(line)

def summary(p):
    frames=list(records(p/"frames.jsonl"))
    result=dict(frames=len(frames),predictions=0)
    if frames:
        result.update(camera_max=max(x["skew"] for x in frames),joint_max=max(x["joint_skew"] for x in frames))
    times=[];ages=[];first=[];grips=[]
    flags=dict(speed=0,angles=0,contacts=0,grip_out=0,ood=0)
    with (p/"index.jsonl").open("w") as idx:
        if not (p/"predictions.jsonl").is_file():return result
        for offset,a in indexed(p/"predictions.jsonl"):
            times.append(a["inference_ms"]);ages.append(a["age_ms"]);first.append(a["first_rad"])
            grips.extend(x[7] for x in a["action"])
            for k in flags:flags[k]+=int(bool(a.get(k,a["sim"].get(k))))
            print(json.dumps([a["frame"],offset]),file=idx)
    if times:
        result.update(predictions=len(times),flags=flags,median_ms=statistics.median(times),
                      p95_age_ms=sorted(ages)[(95*len(ages)-1)//100],max_age_ms=max(ages),
                      first_max=max(first),grip_range=[min(grips),max(grips)])
    return result

def execute(i):
    import fcntl
    with (D/"logs/put-shadow.lock").open("a") as mutex:
        try:fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError("已有独立影子测试")
        _execute(i)

def _execute(i):
    p=ROOT/i
    stop=p/"stop"
    def status(state,**extra):
        with db(True) as c:
            r=get(c,"runtime",i)
            if r["status"]=="stopping" and state in LIVE:return False
            put(c,"runtime",dict(r,status=state,**extra))
            return True
    with db() as c:
        r=get(c,"runtime",i)
        need(valid(c,r["step"]),"模型不可用")
    if stop.exists():
        status("cancelled",ended=now())
        return
    spec={k:r[k] for k in ("step","gpu","duration","readonly")}
    card=available(r['gpu'])
    write(p/"spec.json",spec)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(r['gpu']),JAX_PLATFORMS="cuda",XLA_PYTHON_CLIENT_PREALLOCATE="false",XLA_PYTHON_CLIENT_MEM_FRACTION=".52")
    if not status("loading",started=now(),card=card["name"]):
        status("cancelled",ended=now())
        return
    outcome="cancelled"
    opened=False
    proc=None
    started=check=time.monotonic()
    live=None
    try:
        with (p/"gpu.log").open("wb") as fp:
            proc=subprocess.Popen([D/"environments/train/bin/python","-m","training.shadow",i],stdout=fp,stderr=subprocess.STDOUT,env=env)
            while not stop.exists():
                t=time.monotonic()
                need(proc.poll() is None,"推理进程异常退出，请查看日志")
                if t-check>=4:
                    check=t
                    card=next(x for x in gpu() if x["index"]==r["gpu"])
                    need(all(j["pid"]==proc.pid for j in card["processes"]),"检测到其他 GPU 任务，已停止本次测试")
                    need(shutil.disk_usage(ROOT).free>3*2**30,"磁盘不足")
                if not opened:
                    need(t-started<210,"GPU 预热超时")
                    if not read(p/"ready.json"):
                        time.sleep(.2)
                        continue
                    if not status("connecting"):break
                    opened=True
                    origin=t
                need(not (p/"failure.json").exists(),read(p/"failure.json",{}).get("message","采集异常") or "采集异常")
                need(not (p/"closed.json").exists(),"采集进程已退出")
                write(ROOT/"lease.json",dict(id=i,time=now()))
                frame=read(p/"frame.json")
                if frame:
                    need(t-frame["arrival"]<2.5,"观测已过期")
                    if live is None:
                        live=t
                        if not status("running",observing=now()):break
                    pred=read(p/"prediction.json")
                    need(t-live<5 or (pred and now()-pred["time"]<3),"预测已过期")
                    if t-live>=r["duration"]:
                        need(pred is not None,"没有有效预测")
                        outcome="completed"
                        break
                else:need(t-origin<18,"采集服务未就绪")
                time.sleep(.18)
    finally:
        stop.touch()
        if proc:
            try:proc.wait(4)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:proc.wait(4)
                except subprocess.TimeoutExpired:
                    proc.kill();proc.wait()
        if opened:
            for _ in range(110):
                if (p/"closed.json").exists():break
                time.sleep(.1)
        s=summary(p)
        closed=read(p/"closed.json")
        with db(True) as c:
            put(c,"runtime",dict(get(c,"runtime",i),summary=s,closed=closed))
    if opened and live is not None:need(closed and closed["code"]==0,"采集端未正常关闭")
    status(outcome,ended=now())

def worker():
    import fcntl,traceback
    lock=(ROOT/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    init()
    with db(True) as c:
        for r in rows(c,"runtime",-1):
            if r["status"] in LIVE:
                (ROOT/r["id"]/"stop").touch()
                put(c,"runtime",dict(r,status="interrupted",ended=now(),error="推理服务重启，未恢复采集"))
    while True:
        write(ROOT/"heartbeat.json",{"time":now()})
        with db() as c:
            row=c.execute("SELECT id FROM runtime WHERE json_extract(doc,'$.status') IN ('queued','stopping') ORDER BY created LIMIT 1").fetchone()
        if not row:
            time.sleep(.6)
            continue
        i=row[0]
        try:execute(i)
        except Exception as e:
            traceback.print_exc()
            with db(True) as c:
                put(c,"runtime",dict(get(c,"runtime",i),status="failed",error=str(e)[:350] or type(e).__name__,ended=now()))
        with db(True) as c:event(c,"G1 shadow · "+i+" · "+get(c,"runtime",i)["status"])

if __name__=="__main__":worker()
