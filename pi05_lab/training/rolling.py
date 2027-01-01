"""Single-writer, job-scoped retention for the approved GRASP V2 run."""
import hashlib
import json
import math
import os
import re
import shutil
import time
from pathlib import Path

from backend.core import EX, db, get, read, write, event

ROOT=Path("/data2/pi05-g1/studio-checkpoints")
GIB=2**30
DRAFT="24f97ef232b040cc89a8028af4fe1c02"
POLICY=dict(periodic=3,best_k=2,maximum=5,inflight=1,estimate_gib=60,
            warn_gib=150,floor_gib=100,interval_seconds=30)
BASELINE=dict(mode="full",batch=2,fsdp=2,gpus=[0,1],steps=19737,seed=42,
    lr=1.25e-5,decay_lr=1.25e-6,decay_steps=19737,warmup=500,clip=1.0,
    scheduler="cosine",optimizer="adamw",weight_decay=0.01,ema=True,ema_decay=.99,
    precision="bfloat16",gradient_checkpointing=True,gradient_accumulation=1,
    validation=250,save=500,save_best=True,early_stopping=True,early_start=1000,
    monitor="validation_loss",direction="min",min_delta=0.,relative_min_delta=.005,
    patience=5,warn_patience=2,validation_seed=173,restore_best=True,
    sampling_protocol="grasp-v2-sweep-1",dataset="ecf2285b8d874d6492d266fd9589fa22",
    fixture=False,studio=True,retention=POLICY,rolling_root=DRAFT)


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def validate(cfg):
    for k,v in BASELINE.items():
        require(cfg.get(k)==v,"GRASP V2 configuration mismatch: "+k)
    require(cfg["contract"]["axes"]=={"state":list(range(8)),"actions":list(range(8))},"Body Mask changed")
    if cfg.get("resume"):
        require(0<cfg["resume"]["step"]<cfg["steps"],"Invalid GRASP V2 resume step")


def fingerprint(cfg):
    payload={k:cfg[k] for k in [*BASELINE,"contract","manifest_sha256"]}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def ranked(items):
    valid=[x for x in items if x.get("validation_loss") is not None]
    require(all(math.isfinite(x["validation_loss"]) for x in valid),"Nonfinite validation")
    return sorted(valid,key=lambda x:(x["validation_loss"],x["step"]))[:2]


def keep_set(items):
    recent=sorted([x["step"] for x in items if "periodic" in x["reasons"]])[-3:]
    return set(recent)|{x["step"] for x in ranked(items)}


def reasons_for(items,step,decision):
    result=["periodic"] if step%500==0 else []
    if decision and step in {x["step"] for x in ranked([*items,dict(step=step,validation_loss=decision["loss"])])}:
        result.append("best_k")
    return result


def disk_state(free,estimate):
    return dict(free_gib=free/GIB,write_gib=estimate/GIB,warning=free<150*GIB,
                blocked=free-estimate<100*GIB,time=time.time())


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src,"sha256").hexdigest()


def file_manifest(path):
    files={}
    size=0
    for p in sorted(path.rglob("*")):
        require(not p.is_symlink() and p.stat().st_dev==path.stat().st_dev,"Foreign checkpoint path")
        if p.is_dir():continue
        require(p.is_file() and p.stat().st_nlink==1,"Unexpected checkpoint entry")
        rel=p.relative_to(path).as_posix()
        size+=max(p.stat().st_blocks*512,p.stat().st_size)
        files[rel]=digest(p)
    return dict(size=size,sha256=files)


def verify_tree(path,step):
    """Read the OCDBT indexes and every leaf's chunk inventory, including FSDP shards."""
    import tensorstore as ts
    require((path/"_CHECKPOINT_METADATA").is_file(),"No Orbax commit")
    for part in ("params","train_state"):
        folder=path/part
        tree=read(folder/"_METADATA")["tree_metadata"]
        spec=dict(driver="ocdbt",base=folder.resolve().as_uri()+"/")
        store=ts.KvStore.open(spec).result()
        keys={k.decode() for k in store.list().result()}
        arrays={k[:-8] for k in keys if k.endswith("/.zarray")}
        expected={".".join(str(e["key"]) for e in x["key_metadata"]) for x in tree.values()
                  if not x["value_metadata"]["skip_deserialize"]}
        require(arrays and arrays==expected,"Incomplete Orbax tree: "+part)
        for name in arrays:
            meta=json.loads(store.read(name+"/.zarray").result().value)
            chunks=math.prod(math.ceil(d/c) for d,c in zip(meta["shape"],meta["chunks"],strict=True))
            require(sum(k.startswith(name+"/") and not k.endswith("/.zarray") for k in keys)==chunks,
                    "Missing tensor shards: "+name)
        if part=="train_state":
            counts={x for x in arrays if x.startswith("opt_state.") and x.endswith(".count")}
            require(len(counts)>=2 and any(x.startswith("params.") for x in arrays),"Missing AdamW, schedule or live weights")
            for key in counts|{"step"}:
                a=ts.open(dict(driver="zarr",kvstore=spec,path=key),open=True).result()
                require(int(a.read().result())==step,"Optimizer or schedule counter mismatch")
    return file_manifest(path)


def protected(c,job,step,folder):
    mid=f"{job}-{step}"
    if (folder/".keep").exists():return True
    for t in ("models","checkpoints"):
        m=get(c,t,mid,True) or {}
        if any(m.get(k) for k in ("protected","archived","physical","deployment_candidate","pinned")):return True
    if c.execute("""SELECT 1 FROM exports WHERE json_extract(doc,'$.model')=?
                 AND json_extract(doc,'$.status') IN ('queued','running')""",(mid,)).fetchone():return True
    return bool(c.execute("""SELECT 1 FROM jobs WHERE json_extract(doc,'$.config.resume.job')=?
                AND json_extract(doc,'$.config.resume.step')=? AND json_extract(doc,'$.status')
                IN ('draft','queued','starting','running','stopping')""",(job,step)).fetchone())


def read_resume(cfg):
    ref=cfg["resume"]
    job,step=ref["job"],ref["step"]
    require(re.fullmatch("[a-f0-9]{32}",job),"Invalid source")
    folder=EX/job
    path=folder/"checkpoints"/str(step)
    require(path.resolve(strict=True)==ROOT/job/str(step),"Unexpected resume path")
    record=read(folder/f"verified-{step}.json")
    require(record and record["fingerprint"]==fingerprint(cfg) and record["step"]==step,"Resume contract mismatch")
    require(file_manifest(path)==record["manifest"],"Checkpoint checksum mismatch")
    state=read(path/"assets/lab_state.json")
    require(state["step"]==step and state["fingerprint"]==record["fingerprint"],"Invalid training state")
    require(not state["guard"].get("early_stop"),"This checkpoint already met early stopping")
    # A later checkpoint in the parent may have displaced an earlier top-K member.
    # Reconcile only with still verified candidates at or before the resume boundary.
    available=[]
    for x in state["best_k"]:
        require(re.fullmatch("[a-f0-9]{32}",x["job"]) and 0<x["step"]<=step,"Invalid inherited rank")
        if (ROOT/x["job"]/str(x["step"])).is_dir():available.append(x)
    for marker in folder.glob("saved-*.json"):
        m=read(marker)
        if m["step"]<=step and m.get("verified") and not any(x["step"]==m["step"] for x in available):
            available.append(m)
    state["best_k"]=ranked(available)
    if state["best_k"] and state["guard"].get("best_step")!=state["best_k"][0]["step"]:
        # Never change the saved early-stop reference or stale count.
        best=state["best_k"][0]
        prior=read(ROOT/best["job"]/str(best["step"])/"assets/lab_state.json")["guard"]
        state["guard"].update(best_step=best["step"],best_loss=best["validation_loss"],best_train=prior["train"])
        print("Resume: a prior rank expired. Using the best retained checkpoint before the branch.",flush=True)
    return state


class Rolling:
    def __init__(self,folder,cfg,manager,stopping,previous=None):
        validate(cfg)
        self.folder=folder
        self.job=folder.name
        self.cfg=cfg
        self.manager=manager
        self.stopping=stopping
        self.target=ROOT/self.job
        require(re.fullmatch("[a-f0-9]{32}",self.job) and folder==EX/self.job and folder.resolve()==folder,
                "Unexpected job path")
        require(self.job==DRAFT or cfg.get("resume"),"Not an approved rolling job")
        require(self.target.resolve(strict=True)==self.target and
                (folder/"checkpoints").resolve(strict=True)==self.target,"Unexpected checkpoint mount")
        require(not manager.all_steps() and not list(self.target.iterdir()),"Rolling target must be new")
        self.items=[]
        self.estimate=60*GIB
        if previous:
            for item in previous["best_k"]:
                src=ROOT/item["job"]/str(item["step"])
                if not src.is_dir():continue
                self.items.append(dict(item,inherited=True))
            self.estimate=max(self.estimate,previous["estimate"])
        self.last=0

    def inspect(self,writing=False,blocked_by=None):
        while True:
            if self.stopping():return False
            free=shutil.disk_usage(self.target).free
            status=disk_state(free,self.estimate)
            status["paused"]=bool(blocked_by) or (status["blocked"] if writing else free<100*GIB)
            status["reason"]=blocked_by or ("disk" if status["paused"] else None)
            write(self.folder/"disk.json",status)
            self.last=time.monotonic()
            if not status["paused"]:return True
            if blocked_by:return False
            print("PAUSED disk",status,flush=True)
            time.sleep(5)

    def poll(self):
        if time.monotonic()-self.last>=30:
            return self.inspect()
        return not self.stopping()

    def prune(self,items,prospective=False):
        keep=keep_set(items)
        with db(True) as c:
            current=get(c,"jobs",self.job)
            require(current["config"]==self.cfg and current["status"] in ("running","starting","stopping"),
                    "Unexpected retention owner")
            for x in items:
                if x.get("inherited"):continue
                n=x["step"]
                if protected(c,self.job,n,self.target/str(n)):keep.add(n)
            if len(keep)>5:return None
            if prospective:return True
            for x in items:
                n=x["step"]
                if n in keep or x.get("inherited"):continue
                path=self.target/str(n)
                require(x["job"]==self.job and path.resolve(strict=True)==path and
                        path.parent==self.target and not path.is_mount() and not path.is_symlink(),"Foreign path")
                proof=read(self.folder/f"verified-{n}.json")
                require(proof and proof["fingerprint"]==fingerprint(self.cfg) and proof["step"]==n
                        and n in self.manager.all_steps(),"Unverified checkpoint cannot be pruned")
                require(not any(t.is_symlink() or t.stat().st_dev!=path.stat().st_dev for t in path.rglob("*")),
                        "Foreign files inside checkpoint")
                self.manager.delete(n)
                require(not path.exists(),"Orbax could not remove expired step")
                (self.folder/f"saved-{n}.json").rename(self.folder/f"expired-{n}.json")
                for table in ("models","checkpoints"):
                    c.execute("DELETE FROM "+table+" WHERE id=? AND json_extract(doc,'$.job')=?",
                              (f"{self.job}-{n}",self.job))
                event(c,f"{self.job} expired verified checkpoint {n}")
            return [x for x in items if x["step"] in keep]

    def wait_slots(self,items,prospective):
        while True:
            result=self.prune(items,prospective)
            if result is not None:return result
            self.inspect(blocked_by="protected")
            if self.stopping():return None
            time.sleep(5)

    def save(self,state,data,step,decision,guard):
        from openpi.training import checkpoints
        reasons=reasons_for(self.items,step,decision)
        if not reasons:return
        path=self.target/str(step)
        require(not path.exists() and not path.is_symlink(),"Duplicate checkpoint")
        require(guard.last.get("step")==step,"Rolling save requires a completed validation")
        candidate=dict(job=self.job,step=step,path=str(path),reasons=reasons,
                       validation_loss=decision["loss"] if decision else None)
        items=self.items+[candidate]
        if not self.wait_slots(items,True):return
        if disk_state(shutil.disk_usage(self.target).free,self.estimate)["blocked"]:
            self.items=self.prune(self.items)
            items=self.items+[candidate]
        if not self.inspect(writing=True):return
        start=time.monotonic()
        print("SAVING",step,reasons,flush=True)
        self.manager.wait_until_finished()
        checkpoints.save_state(self.manager,state,data,step)
        self.manager.wait_until_finished()
        require(step in self.manager.all_steps() and path.is_dir(),"Uncommitted checkpoint")
        refs=[{k:x[k] for k in ("job","step","path","reasons","validation_loss")} for x in ranked(items)]
        write(path/"assets"/"lab_state.json",dict(step=step,config=self.cfg,guard=guard.last,train=list(guard.train),
              fingerprint=fingerprint(self.cfg),best_k=refs,estimate=self.estimate))
        if data.data_config().norm_stats is not None:
            require((path/"assets/g1/norm_stats.json").is_file(),"Normalization missing")
        manifest=verify_tree(path,step)
        require(file_manifest(path)==manifest,"Checkpoint checksum changed during read-back")
        self.estimate=max(self.estimate,math.ceil(manifest["size"]*1.10))
        proof=dict(step=step,fingerprint=fingerprint(self.cfg),manifest=manifest)
        write(self.folder/f"verified-{step}.json",proof)
        candidate.update(time=time.time(),seconds=time.monotonic()-start,bytes=manifest["size"],verified=True)
        require(read(self.folder/f"verified-{step}.json")==proof,"Cannot persist integrity record")
        write(self.folder/f"saved-{step}.json",candidate)
        require(read(self.folder/f"saved-{step}.json")==candidate,"Checkpoint marker not committed")
        result=self.wait_slots(items,False)
        require(result is not None,"Retention paused with one protected pending checkpoint")
        self.items=result
        self.publish()
        print("VERIFIED",step,"kept",[x["step"] for x in self.items],flush=True)

    def publish(self,final=False):
        top=ranked(self.items)
        if top:write(self.folder/"best.json",top[0])
        report=dict(top=top,steps=[x["step"] for x in self.items],estimate=self.estimate)
        if final and top:
            report["candidate"]=top[0]
            write(self.folder/"deployment-candidate.json",top[0])
        write(self.folder/"retention.json",report)
