"""Isolated AutoConfig jobs. Called only by the single, serialized LAB worker."""
import json, os, re, signal, subprocess, tempfile, time, statistics, math
from pathlib import Path
from backend.core import D,P,PRO,db,get,put,read,write,need,now,gpu
ROOT=D/"logs/autoconfig"

class Cancelled(Exception):pass

def update(i,**values):
    with db(True) as c:
        row=get(c,"autoconfig",i)
        if row["status"]=="cancelling":raise Cancelled()
        return put(c,"autoconfig",dict(row,**values))

def checkpoint(i):
    with db() as c:
        if get(c,"autoconfig",i)["status"]=="cancelling":raise Cancelled()

def process(i,cmd,env,log,limit,monitor=(),peaks=None):
    started=time.monotonic()
    with log.open("wb") as out:
        p=subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        try:
            while p.poll() is None:
                checkpoint(i)
                need(time.monotonic()-started<limit,"子进程超时")
                if monitor:
                    for card in gpu():
                        idx=int(card["index"])
                        if idx not in monitor:continue
                        peaks[idx]=max(peaks[idx],card["used"])
                        need(all(x["pid"]==p.pid for x in card["processes"]),"检测到外部 GPU 任务，已终止探测")
                time.sleep(.6)
        finally:
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                p.wait()
    if p.returncode:
        with log.open("rb") as f:
            f.seek(max(0,log.stat().st_size-32768))
            msg=f.read().decode(errors="replace")
        if re.search(r"RESOURCE_EXHAUSTED|out of memory|CUDA_ERROR_OUT_OF_MEMORY|Allocator .*ran out",msg,re.I):
            raise MemoryError("GPU OOM")
        raise ValueError(f"进程退出 {p.returncode} · "+msg[-480:])
    return time.monotonic()-started

def signature(cards):
    return [x["uuid"] for x in cards]

def eligible(v):
    return bool(v and v["status"]=="ready" and v.get("contract") and v["kind"]!="history" and not v.get("quality",{}).get("sample_only"))

def fixture():
    source=read(PRO/"fixture1/quality.json")["source"]
    need(source.get("fixture") is True,"隔离测试集不可用")
    return dict(id="fixture1",kind="fixture",contract=source,status="ready")

def limits(mode,n,studio):
    key=mode+str(n)
    p=read(P/"reports/capabilities.json",{}).get(key,{})
    need(p.get("status")=="PASS","该训练组合未经验证")
    if studio:need(read(P/"reports/studio-gates.json",{}).get(key,{}).get("status")=="PASS","Body Mask 未验收")
    return p

def trial(i,root,cfg):
    from backend.worker import T,STUDIO_DISK,capacity,guard_dataset
    cards=gpu()
    ids=cfg["gpus"]
    need(not any(g["processes"] for g in cards if int(g["index"]) in ids),"GPU 已占用")
    # Reserve a disposable directory on the checked, mounted checkpoint volume.
    fraction=capacity(dict(cfg,studio=True),cards)
    guard_dataset(cfg)
    peaks={j:0 for j in ids}
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=",".join(map(str,ids)),JAX_PLATFORMS="cuda",
             XLA_PYTHON_CLIENT_MEM_FRACTION=fraction,PYTHONUNBUFFERED="1")
    if cfg["mode"]=="full" and len(ids)==1:env["XLA_PYTHON_CLIENT_ALLOCATOR"]="platform"
    batch=cfg["batch"]
    path=root/str(batch)
    path.mkdir()
    with tempfile.TemporaryDirectory(prefix=".probe-"+i+"-",dir=STUDIO_DISK) as tmp:
        work=Path(tmp)
        (work/"evaluation").mkdir()
        write(work/"config.json",cfg)
        write(path/"config.json",cfg)
        elapsed=process(i,[T,"-m","training.runner",str(work)],env,path/"train.log",2700,ids,peaks)
        meta=read(work/"metadata.json")
        lines=[json.loads(s) for s in (work/"metrics.jsonl").read_text().splitlines()]
        write(path/"metrics.json",lines)
        precision=read(work/"precision.json")
        saved=read(work/f"saved-{cfg['steps']}.json")
        need(meta.get("changed") and len(lines)==cfg["steps"] and saved,"未验证参数更新或保存")
        need(all(math.isfinite(x[k]) for x in lines for k in ("loss","grad_norm","lr","seconds")),"NaN / Inf")
        stable=lines[2:]
        step=statistics.median(x["seconds"] for x in stable)
        # Per-step wall time includes the dashboard metrics sampler and Python loader.
        intervals=[x["time"]-prev["time"] for prev,x in zip(lines[1:],stable)]
        wall=statistics.median(intervals)
        init=max(0,elapsed-sum(intervals)-lines[-1]["validation_seconds"]-saved["seconds"])
        peak=[max(peaks[j],(b or 0)/2**20) for j,b in zip(ids,meta["peak_bytes"])]
        free=[next(g["total"] for g in cards if g["index"]==j)-b for j,b in zip(ids,peak)]
        jitter=statistics.pstdev(intervals)/wall
        safe=all(f>=max(4096,.08*(f+b)) for b,f in zip(peak,free)) and jitter<.35
        return dict(status="pass",batch=batch,step=step,wall=wall,throughput=batch/wall,
                    peak_mib=peak,free_mib=free,safe=safe,jitter=jitter,elapsed=elapsed,
                    init=init,validation=lines[-1]["validation_seconds"],save=saved["seconds"],
                    bytes=sum(x.stat().st_size for x in (work/"checkpoints").rglob("*") if x.is_file()),
                    loss=[x["loss"] for x in lines],grad_norm=[x["grad_norm"] for x in lines],
                    precision=precision,changed=len(meta["changed"]),sharded=len(meta["sharded"]))

def best(trials):
    ok=[x for x in trials if x.get("safe") and x["status"]=="pass"]
    if not ok:return None
    fastest=max(x["throughput"] for x in ok)
    return max((x for x in ok if x["throughput"]>=.95*fastest),
               key=lambda x:min(x["free_mib"])/(1+x["jitter"]))

def probe(i,root,req):
    with db() as c:v=fixture() if req["dataset"]=="fixture1" else get(c,"versions",req["dataset"])
    need(eligible(v),"该数据集不可用于压力测试")
    mode,n=req["mode"],req["fsdp"]
    first=limits(mode,n,v["kind"]=="studio")["batch"]
    cfg=dict(dataset=v["id"],name="AutoConfig",mode=mode,fsdp=n,gpus=list(range(n)),fixture=v["kind"]=="fixture",
             studio=v["kind"]=="studio",manifest_sha256=v.get("manifest_sha256"),probe=True,
             contract=v["contract"],seed=42,lr=2.5e-5,warmup=1,steps=7,save=7,validation=7)
    cards=gpu()
    trials=[]
    commit = (P / "reports/openpi-version.txt").read_text().splitlines()[0]
    update(i,devices=signature(cards),trials=[],hardware=cards,commit=commit)
    for j in range(req["rounds"]):
        checkpoint(i)
        batch=first*2**j
        if batch>512:break
        update(i,stage=f"Batch {batch} · 编译、预热、更新、验证和临时保存",current=batch)
        try:
            result=trial(i,root,dict(cfg,batch=batch))
        except Cancelled:raise
        except Exception as exc:
            result=dict(status="oom" if isinstance(exc,MemoryError) else "error",batch=batch,error=str(exc)[:550])
        trials.append(result)
        update(i,trials=trials)
        if not result.get("safe"):break
        time.sleep(2)
    selected=best(trials)
    summary=dict(trials=trials,best=selected,devices=signature(cards),synthetic=cfg["fixture"],
                 commit=commit,mode=mode,fsdp=n,dataset=v["id"])
    write(root/"report.json",summary)
    need(selected,"无满足显存及稳定性约束的候选 · "+trials[-1].get("error","余量不足或耗时波动过大"))
    return summary

def execute(i):
    try:
        item=update(i,status="running",started=now(),stage="检查资源")
        root=ROOT/i
        root.mkdir(parents=True)
        if item["kind"]=="probe":result=probe(i,root,item["request"])
        else:
            from backend.autoplan import recommend
            result=recommend(i,root,item["request"])
        update(i,status="completed",stage="完成",ended=now(),result=result)
    except Cancelled:
        with db(True) as c:
            put(c,"autoconfig",dict(get(c,"autoconfig",i),status="cancelled",stage="已取消",ended=now()))
