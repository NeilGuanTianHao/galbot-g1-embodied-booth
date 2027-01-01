import fcntl, subprocess, traceback, signal, sys, tarfile, hashlib, tempfile
from backend.core import *
from training.validation_guard import checkpoint_budget
from backend.train_watch import Watch,stop_child,failure_reason
from backend.upload import publish
from backend.autoprobe import execute as auto_run
T=str(D/"environments/train/bin/python")
def isolation_reason(cards):
    known=read(P/"configs/shared-gpu.json",{})
    for card in cards:
        for proc in card["processes"]:
            pid=proc["pid"]
            records=known.get(card["uuid"],[])
            if isinstance(records,dict): records=[records]
            try:
                task=psutil.Process(pid)
                created=task.create_time()
                if task.username()=="pi05": continue
            except psutil.Error:
                return "GPU 进程正在切换，暂缓训练"
            if not any(pid==r["pid"] and abs(created-r["start"])<.1 for r in records):
                label="Qwen3-TTS" if pid==1247678 and abs(created-1797413784.34)<.1 else "外部进程"
                return f'GPU {int(card["index"])} 正由 {label}（PID {pid}）占用，训练已隔离'
    return None

STUDIO_DISK=Path("/data2/pi05-g1/studio-checkpoints")
def capacity(cfg,cards=None):
    if cards is None: cards=gpu()
    reason=isolation_reason(cards)
    need(not reason,reason)
    by_index={int(g["index"]):g for g in cards}
    need(all(x in by_index for x in cfg["gpus"]),"未找到所选 GPU")
    selected=[by_index[x] for x in cfg["gpus"]]
    for card in selected:
        known=read(P/"configs/shared-gpu.json",{})
        for process in card["processes"]:
            records=known.get(card["uuid"],[])
            if isinstance(records,dict): records=[records]
            try: created=psutil.Process(process["pid"]).create_time()
            except psutil.Error: raise ValueError("GPU 进程已改变，请稍后重试")
            approved=any(process["pid"]==record["pid"] and abs(created-record["start"])<.1 for record in records)
            need(cfg["mode"]=="lora" and approved,f'GPU {int(card["index"])} · PID {process["pid"]} 正在占用，当前调度策略禁止与其共享')
        need(card["util"]<10,f'GPU {int(card["index"])} 利用率为 {int(card["util"])}%，达到 10% 暂停启动阈值')
    low=cfg["mode"]=="lora"
    dual=len(selected)==2
    floor=(19200 if dual else 41000) if low else (43500 if dual else 72800)
    need(min(g["free"] for g in selected)>=floor,"当前空闲显存不足")
    need(psutil.virtual_memory().available>=26*2**30,"可用主存不足")
    saves=checkpoint_budget(cfg)
    disk=D
    if cfg.get("studio"):
        disk=STUDIO_DISK
        need(disk.is_dir() and disk.resolve()==disk and os.path.ismount("/data2") and
             subprocess.check_output(["findmnt","-rn","-M","/data2","-o","UUID"],text=True).strip()=="7add86af-a949-4111-b3de-9d3033efe7a2",
             "正式训练盘未挂载或 UUID 不匹配")
        need(shutil.disk_usage(D).free>24*2**30,"日志及导出盘空间不足")
    if cfg.get("qualification_dir"):
        disk=Path("/data2/pi05-g1/full-tests")
        need(not low and cfg.get("fixture") and Path(cfg["qualification_dir"]).parent==disk and
             os.path.ismount("/data2") and disk.resolve()==disk and disk.is_dir() and
             subprocess.check_output(["findmnt","-rn","-M","/data2","-o","UUID"],text=True).strip()=="7add86af-a949-4111-b3de-9d3033efe7a2",
             "验收盘未挂载或路径不匹配")
        need(shutil.disk_usage(D).free>20*2**30,"日志盘空间不足")
    reserve=(saves+1)*60+100 if cfg.get("retention") else (saves+1)*(13 if low else 54)+16
    need(shutil.disk_usage(disk).free>reserve*2**30,f"最多 {saves} 份快照，需预留 {reserve} GiB。请增大验证或保存间隔，或对齐两者")
    return ".19" if low and dual else ".5" if low else ".90" if dual else ".94"
def guard_dataset(cfg):
    if cfg.get("studio"):
        root=PRO/cfg["dataset"]
        sums=root/"SHA256SUMS"
        need(hashlib.sha256(sums.read_bytes()).hexdigest()==cfg["manifest_sha256"],"数据集摘要已更改")
        for line in sums.read_text().splitlines():
            expected,rel=line.split("  ",1)
            with (root/rel).open("rb") as f: need(hashlib.file_digest(f,"sha256").hexdigest()==expected,"数据版本校验失败 "+rel)

def studio(i):
    from backend.intake import INBOX
    with db(True) as c:
        plan=get(c,"builds",i)
        put(c,"builds",dict(plan,status="running"))
    folder=D/"logs"/("studio-"+i)
    folder.mkdir()
    write(folder/"review.json",plan)
    out=PRO/i
    count=sum(s["end"]-s["start"] for t in plan["items"] for s in t["review"]["segments"])
    need(shutil.disk_usage(PRO).free>count*len(plan["contract"]["views"])*224*224*4+32*2**30,"发布磁盘预算不足")
    log=folder/"publish.log"
    from backend.mcap_rules import FORMAT
    env=dict(os.environ,JAX_PLATFORMS="cpu",CUDA_VISIBLE_DEVICES="")
    if plan["contract"].get("format")==FORMAT:
        env["PYTHONPATH"]=os.pathsep.join(filter(None,[str(D/"environments/mcap-read"),env.get("PYTHONPATH")]))
    with tempfile.TemporaryDirectory(prefix=".publish-",dir=PRO) as tmp:
        stage=Path(tmp)/i
        with log.open("wb") as f:
            run=subprocess.run([T,"-m","adapters.publish",str(INBOX),str(folder/"review.json"),str(stage)],
                stdout=f,stderr=subprocess.STDOUT,env=env)
        if run.returncode: raise ValueError(log.read_text(errors="replace")[-600:] or "发布异常")
        need(not out.exists(),"版本目录已存在")
        # Moving across directories needs write permission on the directory itself (..).
        stage.chmod(0o750)
        stage.rename(out)
        out.chmod(0o550)
    with db(True) as c:
        v=get(c,"versions",i)
        put(c,"versions",dict(v,status="ready",quality=read(out/"quality.json"),contract=plan["contract"],
            manifest_sha256=hashlib.sha256((out/"SHA256SUMS").read_bytes()).hexdigest(),
            bytes=sum(p.stat().st_size for p in out.rglob("*") if p.is_file())))
        put(c,"builds",dict(plan,status="ready",ended=now()))

def train_job(i):
    with db(True) as c:
        job=get(c,"jobs",i)
        if job["status"]=="stopped": return
        cfg=job["config"]
        need(job["status"]=="queued","任务状态不一致")
        job.update(status="starting",started=now(),hardware=system())
        collect(c,job)
    folder=EX/i
    if cfg.get("retention"):
        need(read(folder/"config.json")==cfg,"草稿与磁盘配置不一致")
    guard_dataset(cfg)
    # Queued jobs can wait behind a probe. Recheck expanded batches at dispatch.
    cards = gpu()
    key = cfg["mode"] + str(cfg["fsdp"])
    baseline = read(P / "reports/capabilities.json", {}).get(key, {}).get("batch", 0)
    if cfg["batch"] > baseline:
        from backend.autoplan import verified_batch
        with db() as c:
            version = get(c, "versions", cfg["dataset"])
            need(verified_batch(c, version, cfg["mode"], cfg["fsdp"], cfg["batch"], cards),
                 "较大 Batch 的验证已失效或显存不足，请重新计算配置")
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=",".join(map(str,cfg["gpus"])),XLA_PYTHON_CLIENT_MEM_FRACTION=capacity(cfg,cards))
    if cfg.get("studio"):
        dest=STUDIO_DISK/i
        dest.mkdir()
        (folder/"checkpoints").symlink_to(dest,target_is_directory=True)
    if cfg["mode"]=="full" and len(cfg["gpus"])==1:
        # The 14.83 GiB step buffer needs a contiguous allocation after init.
        env["XLA_PYTHON_CLIENT_ALLOCATOR"]="platform"
    if cfg.get("qualification_dir"):
        need((folder/"checkpoints").resolve()==Path("/data2/pi05-g1/full-tests")/i,"验收目录不匹配")
    watch=Watch(folder,cards) if cfg.get("retention") else None
    if watch:
        watch.tick()
        env["NCCL_DEBUG"]="WARN"
    with (folder/"train.log").open("ab",buffering=0) as log:
        proc=subprocess.Popen([T,"-m","training.runner",str(folder)],stdout=log,stderr=subprocess.STDOUT,env=env)
        sent=False
        try:
            while proc.poll() is None:
                if watch:watch.tick()
                with db(True) as c:
                    job=get(c,"jobs",i)
                    if job["status"]=="stopping":
                        if not sent and (folder/"metadata.json").exists(): proc.send_signal(signal.SIGTERM); sent=True
                    else: job.update(status="running",pid=proc.pid)
                    collect(c,job)
                time.sleep(1)
        except Exception as exc:
            log.write((f"LAB worker safety stop: {exc}\n").encode())
            raise
        finally:
            stop_child(proc)
    with db(True) as c:
        job=get(c,"jobs",i)
        if proc.returncode:raise RuntimeError(failure_reason(folder/"train.log",proc.returncode))
        from backend.autofeedback import collect_summary
        job["feedback"]=collect_summary(job)
        reason=read(folder/"metadata.json",{}).get("stop_reason","manual" if sent else "finished")
        job.update(status="stopped" if reason in ("manual","early_stop") else "completed",
                   stop_reason=reason,ended=now())
        collect(c,job)

def convert(i):
    out=PRO/i
    with (D/"logs"/(i+".log")).open("ab") as log:
        subprocess.run([T,"-m","adapters.convert",str(RAW/i/"content"),str(out)],check=True,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,JAX_PLATFORMS="cpu",CUDA_VISIBLE_DEVICES=""))
    with db(True) as c:
        item=get(c,"versions",i)
        item.update(status="ready",quality=read(out/"quality.json"))
        put(c,"versions",item)

def export(i):
    with db() as c:
        v=get(c,"exports",i)
        model=get(c,"models",v["model"])
        cfg=get(c,"jobs",model["job"])["config"] if model["mode"]!="base" else None
    src=Path(model["path"])
    files={str(p.relative_to(src)):p for p in src.rglob("*") if p.is_file()}
    need(shutil.disk_usage(D).free>sum(p.stat().st_size for p in files.values())+16*2**30,"不足以导出")
    stage=D/"exports"/i
    stage.mkdir()
    if cfg:
        job=EX/model["job"]
        meta=read(job/"metadata.json")
        quality=read(PRO/cfg["dataset"]/"quality.json")
        write(stage/"configuration.json",cfg)
        write(stage/"dataset_metadata.json",quality)
        if cfg.get("contract",{}).get("axes"):
            shutil.copy(P/"training/masked.py",stage/"masked.py")
            for name in ("SHA256SUMS","review.json"):
                src_meta=PRO/cfg["dataset"]/name
                if src_meta.is_file(): shutil.copy(src_meta,stage/("dataset_"+name))
        write(stage/"io_contract.json",dict(cfg["contract"],state_dim=quality["state_dim"],action_dim=quality["action_dim"],fps=quality["fps"],horizon=50,model_channels=32,resolution=[224,224],image_format="RGB uint8 HWC",normalization="q01/q99",release="fixture-only" if cfg["fixture"] else "offline"))
        write(stage/"evaluation.json",read(job/"evaluation"/f'{model["step"]}.json',{"status":"NOT TESTED"}))
        write(stage/"provenance.json",{"model":model,"training":meta,"contents":"Complete trained parameters including LoRA and non-LoRA updates" if cfg["mode"]=="lora" else "Full parameters"})
        shutil.copytree(src/"assets",stage/"normalization")
    else:
        shutil.copy(P/"reports/base-verified.json",stage/"provenance.json")
        write(stage/"configuration.json",{"model":"pi05_base","pi05":True,"purpose":"pretraining base"})
    shutil.copy(P/"reports/openpi-version.txt",stage/"openpi-version.txt")
    shutil.copy(P/"openpi/uv.lock",stage/"uv.lock")
    shutil.copy(D/"cache/openpi/big_vision/paligemma_tokenizer.model",stage/"paligemma_tokenizer.model")
    pack={"checkpoint/"+k:v for k,v in files.items()}
    pack.update({str(p.relative_to(stage)):p for p in stage.rglob("*") if p.is_file()})
    with (stage/"SHA256SUMS").open("w") as sums:
        for key,path in pack.items():
            with path.open("rb") as f: sums.write(hashlib.file_digest(f,"sha256").hexdigest()+"  "+key+"\n")
    pack["SHA256SUMS"]=stage/"SHA256SUMS"
    tar=stage/"model.tar.part"
    with tarfile.open(tar,"w") as a:
        for key,path in pack.items(): a.add(path,arcname=key,recursive=False)
    with tarfile.open(tar,"r") as a:
        for line in (stage/"SHA256SUMS").read_text().splitlines():
            sha,k=line.split("  ",1)
            with a.extractfile(k) as f: need(hashlib.file_digest(f,"sha256").hexdigest()==sha,"导出包校验失败")
    tar.rename(stage/"model.tar")
    with db(True) as c: put(c,"exports",dict(v,status="ready",size=(stage/"model.tar").stat().st_size))

def run(task):
    kind,i=task["kind"],task["ref"]
    msg=None
    try:
        {"autoconfig":auto_run,"studio":studio,"train":train_job,"publish":publish,"convert":convert,"export":export}[kind](i)
    except Exception as e:
        traceback.print_exc()
        msg=str(e)
        if kind=="convert":
            log=D/"logs"/(i+".log")
            if log.exists(): msg=log.read_text(errors="replace")[-600:]
    with db(True) as c:
        if msg:
            t={"autoconfig":"autoconfig","studio":"versions","train":"jobs","publish":"uploads","convert":"versions","export":"exports"}[kind]
            if kind=="studio": put(c,"builds",dict(get(c,"builds",i),status="failed",error=msg,ended=now()))
            v=get(c,t,i)
            v.update(status="failed",error=msg,ended=now())
            if t=="jobs": collect(c,v)
            else: put(c,t,v)
        task.update(status="failed" if msg else "done",error=msg,ended=now())
        put(c,"tasks",task)
        event(c,f"{kind} {i} {msg or 'completed'}")
def worker():
    lock=(D/"database/worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    bootstrap()
    with db(True) as c:
        for table,states in [("autoconfig",["running","queued","cancelling"]),("builds",["running","queued"]),("tasks",["running","queued"]),("jobs",["starting","running","queued","stopping"]),("uploads",["verifying"]),("versions",["converting"]),("exports",["queued"])]:
            for v in rows(c,table,100000):
                if v["status"] in states:
                    v.update(status="interrupted",ended=now(),error="Worker restarted. Manual review required.")
                    if table=="jobs": collect(c,v)
                    else: put(c,table,v)
    while True:
        with db(True) as c:
            row=c.execute("SELECT doc FROM tasks WHERE json_extract(doc,'$.status')='queued' ORDER BY created LIMIT 1").fetchone()
            if row:
                task=json.loads(row[0])
                task["status"]="running"
                put(c,"tasks",task)
        if row: run(task)
        else: time.sleep(.7)
if __name__=="__main__": worker()
