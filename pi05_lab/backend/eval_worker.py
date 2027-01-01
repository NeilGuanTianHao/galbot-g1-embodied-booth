"""A single low priority consumer, independent of the training worker."""
import fcntl,traceback
from backend.assessment import ROOT,checkpoint
from backend.core import *

def training(c):
    return shadow_busy(c) or c.execute("SELECT 1 FROM tasks WHERE json_extract(doc,'$.kind') IN ('train','autoconfig') AND json_extract(doc,'$.status') IN ('queued','running') LIMIT 1").fetchone() or any(x["status"] in ("queued","starting","running","stopping") for x in rows(c,"jobs",-1))

def available():
    if psutil.virtual_memory().available<18*2**30 or shutil.disk_usage(D).free<4*2**30:return []
    return [int(x["index"]) for x in gpu() if not x["processes"] and x["util"]<10 and x["free"]>=32000]

def finish(i,status,**fields):
    with db(True) as c:
        r=get(c,"assessments",i)
        if r["status"]=="cancelling":status="cancelled"
        put(c,"assessments",dict(r,status=status,ended=now(),**fields))
        event(c,"evaluation "+i+" "+status)

def execute(r):
    i=r["id"]
    p=ROOT/i
    p.mkdir(mode=0o700)
    write(p/"spec.json",r)
    need(r["gpu"] in available(),"GPU 状态变化，请重新排队")
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(r["gpu"]),XLA_PYTHON_CLIENT_PREALLOCATE="false")
    with (p/"eval.log").open("wb") as log:
        proc=subprocess.Popen([D/"environments/train/bin/python","-m","training.assessment",p],env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            check_at=0
            while proc.poll() is None:
                if now()>=check_at:
                    card=next(x for x in gpu() if x["index"]==r["gpu"])
                    need(not any(x["pid"]!=proc.pid for x in card["processes"]),"发现外部 GPU 任务，已释放评估进程")
                    check_at=now()+5
                with db() as c:
                    if get(c,"assessments",i)["status"]=="cancelling":raise InterruptedError("用户取消")
                    need(not training(c),"训练优先，已停止评估")
                need(now()-r["started"]<7200,"评估超时")
                time.sleep(1)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(10)
                except subprocess.TimeoutExpired:proc.kill(); proc.wait()
    need(proc.returncode==0 and (p/"result.json").is_file(),"评估失败 "+(p/"eval.log").read_text(errors="replace")[-300:])
    finish(i,"completed")

def tick():
    with db() as c:
        row=c.execute("SELECT id FROM assessments WHERE json_extract(doc,'$.status')='queued' ORDER BY created LIMIT 1").fetchone()
        if not row or training(c):return
    cards=available()
    if not cards:return
    i=row[0]
    with db(True) as c:
        r=get(c,"assessments",i)
        if r["status"]!="queued" or training(c):return
        r.update(status="running",gpu=cards[0],started=now())
        put(c,"assessments",r)
    try:
        with db() as c:checkpoint(c,r["model"])
        execute(r)
    except Exception as exc:
        traceback.print_exc()
        finish(i,"failed",error=str(exc))

if __name__=="__main__":
    ROOT.mkdir(exist_ok=True)
    lock=(ROOT/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    init()
    with db(True) as c:
        for x in rows(c,"assessments",-1):
            if x["status"] in ("running","cancelling"):put(c,"assessments",dict(x,status="interrupted",ended=now()))
    while True:
        try:tick()
        except Exception:traceback.print_exc()
        time.sleep(4)

