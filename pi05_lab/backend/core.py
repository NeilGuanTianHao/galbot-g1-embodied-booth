import contextlib, sqlite3, os, time, json, uuid, subprocess, shutil, re
from pathlib import Path
import psutil
from functools import lru_cache
from training.validation_guard import Guard
P=Path("/opt/pi05-g1")
D=Path(os.getenv("LAB_DATA","/data/pi05-g1"))
DB=D/"database/lab.sqlite"
EX=D/"experiments"
RAW=D/"datasets/raw"
PRO=D/"datasets/processed"
TABLES="datasets versions uploads jobs experiments metrics models checkpoints events tasks exports captures reviews revisions members sessions tags builds capture_queue autoconfig runtime assessments bench_trials".split()
def uid(): return uuid.uuid4().hex
def now(): return time.time()
def read(path,default=None):
    return json.loads(path.read_text()) if path.is_file() else default
def write(path,data):
    tmp=path.with_name(path.name+"."+uid()+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))
    tmp.replace(path)
def need(cond,message):
    if not cond: raise ValueError(message)

@contextlib.contextmanager
def db(write=False):
    con=sqlite3.connect(DB,timeout=20)
    try:
        if write: con.execute("BEGIN IMMEDIATE")
        yield con
        con.commit()
    finally: con.close()

def init():
    DB.parent.mkdir(parents=True,exist_ok=True)
    with db() as c:
        c.execute("PRAGMA journal_mode=WAL")
        version=c.execute("PRAGMA user_version").fetchone()[0]
        if version in (0,1):
            for t in TABLES:
                c.execute(f"CREATE TABLE IF NOT EXISTS {t}(id TEXT PRIMARY KEY, created REAL NOT NULL, doc TEXT NOT NULL)")
                c.execute(f"CREATE INDEX IF NOT EXISTS {t}_time ON {t}(created)")
            c.execute("PRAGMA user_version=2")
        elif version!=2: raise RuntimeError("Unknown database version")
        c.execute("CREATE TABLE IF NOT EXISTS autoconfig(id TEXT PRIMARY KEY, created REAL NOT NULL, doc TEXT NOT NULL)")
        c.execute("CREATE INDEX IF NOT EXISTS autoconfig_time ON autoconfig(created)")
        c.execute("CREATE TABLE IF NOT EXISTS runtime(id TEXT PRIMARY KEY, created REAL NOT NULL, doc TEXT NOT NULL)")
        for t in ("assessments","bench_trials"):
            c.execute(f"CREATE TABLE IF NOT EXISTS {t}(id TEXT PRIMARY KEY, created REAL NOT NULL, doc TEXT NOT NULL)")
        # Keep queue membership independent of snapshots replaced by the QA worker.
        c.execute("CREATE TABLE IF NOT EXISTS capture_queue(id TEXT PRIMARY KEY, created REAL NOT NULL, doc TEXT NOT NULL)")

def get(c,t,i,optional=False):
    assert t in TABLES
    row=c.execute(f"SELECT doc FROM {t} WHERE id=?",(i,)).fetchone()
    if not row and not optional: raise KeyError(i)
    return json.loads(row[0]) if row else None

def put(c,t,item):
    assert t in TABLES
    item.setdefault("created",now())
    c.execute(f"INSERT INTO {t} VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET doc=excluded.doc",(item["id"],item["created"],json.dumps(item,allow_nan=False,ensure_ascii=False)))
    return item
def rows(c,t,limit=1000):
    assert t in TABLES
    return [json.loads(x[0]) for x in c.execute(f"SELECT doc FROM {t} ORDER BY created DESC LIMIT ?",(limit,))]
def event(c,msg): put(c,"events",dict(id=uid(),message=msg))
SHADOW_LIVE=("queued","loading","connecting","running","stopping")
def shadow_busy(c):
    return c.execute("SELECT 1 FROM runtime WHERE json_extract(doc,'$.status') IN (?,?,?,?,?) LIMIT 1",SHADOW_LIVE).fetchone()

def evaluating(c):
    return c.execute("SELECT 1 FROM assessments WHERE json_extract(doc,'$.status') IN ('running','cancelling') LIMIT 1").fetchone()
def queue(c,kind,ref):
    if kind in ("train","autoconfig"):
        need(not evaluating(c),"离线评估进行中，请先取消或等待结束")
        need(not shadow_busy(c),"真机只读测试期间暂停 GPU 任务")
    return put(c,"tasks",dict(id=uid(),kind=kind,ref=ref,status="queued"))
def gpu():
    fields=["index","name","total","used","free","util","temp","power","limit","uuid"]
    def query(group,q):
        s=subprocess.check_output(["nvidia-smi","--query-"+group+"="+q,"--format=csv,noheader,nounits"],text=True,timeout=7)
        return [[v.strip() for v in l.split(",")] for l in s.strip().splitlines() if l]
    data=query("gpu","index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw,power.limit,uuid")
    apps=query("compute-apps","gpu_uuid,pid,used_gpu_memory")
    result=[]
    for row in data:
        item={k:float(v) if k not in ("name","uuid") and re.fullmatch(r"[0-9.]+",v) else v for k,v in zip(fields,row)}
        item["processes"]=[dict(pid=int(p),mib=m) for u,p,m in apps if u==item["uuid"]]
        result.append(item)
    return result
def system():
    vm=psutil.virtual_memory()
    disk=shutil.disk_usage(D)
    net=psutil.net_io_counters()
    try: cards=gpu(); error=None
    except Exception as e: cards=[]; error=str(e)
    return dict(time=now(),gpu=cards,error=error,cpu=psutil.cpu_percent(.12),cores=psutil.cpu_count(),ram=[vm.total-vm.available,vm.total],disk=[disk.used,disk.total,disk.free],network=[net.bytes_recv,net.bytes_sent],links=[k for k,v in psutil.net_if_stats().items() if v.isup and k!="lo"])

@lru_cache(maxsize=16)
def historic_guard(path,interval,steps):
    guard=Guard(dict(validation=interval,steps=steps))
    with path.open() as f:
        for line in f:
            if not line.endswith("\n"): break
            m=json.loads(line)
            guard.observe(m["step"],m["loss"],m.get("validation_loss"),m.get("train_eval_loss"))
    return guard.last

def with_history(job):
    # Read-only replay for pre-guard experiments. No retroactive checkpoint flags.
    cfg=job["config"]
    if "save_best" not in cfg and job["status"] in ("completed","stopped") and "guard" not in job:
        path=EX/job["id"]/"metrics.jsonl"
        if path.is_file() and cfg.get("validation"):
            try:
                state=historic_guard(path,cfg["validation"],cfg["steps"])
                if state: return dict(job,guard=dict(state,historical=True))
            except (ValueError,KeyError,TypeError,OSError):
                pass
    return job

@lru_cache(maxsize=12)
def chart_metrics(i,end):
    # Keep all validation results, the newest steps and a bounded training trace.
    if not end: return []
    with db() as c:
        rows=c.execute("""SELECT doc FROM metrics WHERE id>=? AND id<?
            AND (CAST(substr(id,?) AS INTEGER)%?=0 OR CAST(substr(id,?) AS INTEGER)>?
                 OR instr(doc,'"validation_loss"')>0)""",
            (i+"-",i+".",len(i)+2,1+end//1500,len(i)+2,end-8))
        return sorted((json.loads(x[0]) for x in rows),key=lambda x:x["step"])

def collect(c,job):
    folder=EX/job["id"]
    metric=folder/"metrics.jsonl"
    if metric.exists():
        with metric.open() as f:
            f.seek(job.get("offset",0))
            while line:=f.readline():
                if not line.endswith("\n"): break
                m=json.loads(line)
                put(c,"metrics",dict(id=job["id"]+"-"+str(m["step"]),job=job["id"],**m))
                job["last"]=m
                if "guard" in m:
                    job["guard"]=m["guard"]
                    if m["guard"]["warning"]:
                        event(c,f'{job["id"]} step {m["step"]} validation {m["guard"]["warning"]}')
                job["offset"]=f.tell()
    progress=read(folder/"validation-progress.json")
    job.pop("validating",None)
    if job["status"]=="running" and progress and progress["step"]>job.get("last",{}).get("step",0):
        job["validating"]=progress
    best=read(folder/"best.json")
    if best: job["best"]=best
    rolling=job["config"].get("retention")
    ranks={}
    if rolling:
        job["storage"]=read(folder/"disk.json",{})
        watch=read(folder/"watch.json",{})
        if watch.get("time",0)>job["storage"].get("time",0):job["storage"].update(watch)
        retention=read(folder/"retention.json",{})
        job["retention"]=retention
        ranks={x["step"]:k for k,x in enumerate(retention.get("top",[]),1) if x["job"]==job["id"]}
        if job["status"] in ("completed","stopped") and retention.get("candidate"):
            job["deployment_candidate"]=retention["candidate"]
    for path in folder.glob("saved-*.json"):
        saved=read(path)
        i=job["id"]+"-"+str(saved["step"])
        existing=get(c,"models",i,True)
        is_best=bool(best and best["step"]==saved["step"])
        if rolling:
            if saved.pop("job",None)!=job["id"] or not saved.get("verified"):
                raise ValueError("Invalid rolling checkpoint registration")
            if not Path(saved["path"]).is_dir():continue
        candidate=job.get("deployment_candidate") or {}
        flags=dict(best=is_best)
        if rolling:
            flags.update(best_rank=ranks.get(saved["step"]),
                         deployment_candidate=candidate.get("job")==job["id"] and candidate.get("step")==saved["step"])
        if not existing:
            item=dict(id=i,job=job["id"],mode=job["config"]["mode"],dataset=job["config"]["dataset"],archived=False,fixture=job["config"]["fixture"],created=saved["time"],**saved)
            item.update(flags)
            put(c,"checkpoints",item)
            put(c,"models",item)
        elif any(existing.get(k)!=v for k,v in flags.items()):
            put(c,"models",dict(existing,**flags))
            put(c,"checkpoints",dict(get(c,"checkpoints",i),**flags))
    put(c,"jobs",job)
    put(c,"experiments",job)

def register(c,i,kind,name):
    quality=read(PRO/i/"quality.json")
    v=dict(id=i,name=name,version=1,kind=kind,status="ready",quality=quality,bytes=sum(p.stat().st_size for p in (PRO/i).rglob("*") if p.is_file()))
    if kind=="fixture": v["contract"]=quality["source"]
    put(c,"datasets",dict(id=i,name=name))
    put(c,"versions",v)

def retired(c,table,key):
    return c.execute("SELECT 1 FROM retired_fixture WHERE tab=? AND id=?",(table,key)).fetchone()

def bootstrap():
    init()
    with db(True) as c:
        c.execute("CREATE TABLE IF NOT EXISTS retired_fixture(tab TEXT, id TEXT, created REAL NOT NULL, doc TEXT NOT NULL, PRIMARY KEY(tab,id))")
        if not get(c,"models","base",True) and (P/"reports/base-verified.json").exists():
            put(c,"models",dict(id="base",mode="base",archived=False,path=str(D/"models/pi05_base")))
        for i,kind,name in [("fixture1","fixture","Synthetic • IO verification"),("history-2","history","G1 · handover_doll · 只读抽样")]:
            if not retired(c,"versions",i) and (PRO/i/"quality.json").exists() and not get(c,"versions",i,True): register(c,i,kind,name)
        for f in EX.glob("*/metadata.json"):
            folder=f.parent
            if not re.fullmatch(r"(ftcheck|dual)\d+",folder.name) or retired(c,"jobs",folder.name) or get(c,"jobs",folder.name,True): continue
            meta=read(f)
            if "ended" in meta:
                collect(c,dict(id=folder.name,status="completed",config=read(folder/"config.json"),created=meta["started"],started=meta["started"],ended=meta["ended"]))
if __name__=="__main__": bootstrap()
