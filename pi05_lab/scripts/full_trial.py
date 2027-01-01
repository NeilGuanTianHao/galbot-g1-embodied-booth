"""Operator-only Full fixture admission. Jobs run through the regular queue."""
import argparse
from backend.core import EX, db, rows, get, need, uid, Path, write, collect, queue
from backend.worker import capacity

def submit(n, parent, ema):
    i=uid()
    with db(True) as c:
        need(not any(t["status"] in ("running","queued") for t in rows(c,"tasks",100000)), "worker busy")
        ds=get(c,"versions","fixture1")
        need(ds["kind"]=="fixture" and ds["status"]=="ready","missing fixture")
        dest=Path("/data2/pi05-g1/full-tests")/i
        cfg=dict(name=f"Full FT · {n} GPU · Fixture · "+("resume" if parent else "initial"),
                 mode="full",gpus=list(range(n)),fsdp=n,batch=n,dataset=ds["id"],lr=2.5e-5,
                 steps=3 if parent else 2,save=2,validation=2,warmup=1000,seed=42,
                 fixture=True,contract=ds["contract"],ema=ema,qualification_dir=str(dest))
        if parent:
            old=get(c,"jobs",parent)
            need(old["status"]=="completed" and all(old["config"][k]==cfg[k] for k in ("mode","gpus","ema","dataset","batch","contract")),"incompatible parent")
            get(c,"checkpoints",parent+"-2")
            cfg.update(resume=dict(job=parent,step=2))
        capacity(cfg)
        dest.mkdir()
        folder=EX/i
        (folder/"evaluation").mkdir(parents=True)
        (folder/"checkpoints").symlink_to(dest,target_is_directory=True)
        write(folder/"config.json",cfg)
        collect(c,dict(id=i,config=cfg,status="queued"))
        queue(c,"train",i)
    print(i)

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("gpu_count",type=int,choices=(1,2))
    a.add_argument("--parent")
    a.add_argument("--no-ema",action="store_true")
    args=a.parse_args()
    submit(args.gpu_count,args.parent,not args.no_ema)
