"""Offline Full qualification during an exclusive GPU window. No workload eviction."""
import argparse,fcntl,sys,subprocess,os,shutil
from backend.core import *
from backend.worker import capacity,T
def test(n,preflight):
    cards=gpu()[:n]
    need(len(cards)==n,"GPU count")
    mode="full"+str(n)
    if any(g["processes"] for g in cards):
        print(mode,"BLOCKED: release existing compute jobs first. No jobs were stopped.")
        return False
    cfg=dict(mode="full",gpus=list(range(n)),batch=n,fsdp=n,steps=3,save=2)
    capacity(cfg)
    need(shutil.disk_usage(D).free>185*2**30,"Allow 185 GiB for qualification")
    if preflight:
        print(mode,"Preflight OK; runtime NOT TESTED")
        return True
    key="full"+str(n)+uid()[:8]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=",".join(map(str,cfg["gpus"])),XLA_PYTHON_CLIENT_MEM_FRACTION=".94")
    ids=[]
    for suffix in ["a","b"]:
        i=key+suffix
        log=D/"logs"/(i+".log")
        with log.open("xb") as f:
            code=subprocess.call([T,"tests/smoke.py","full",i,*ids],stdout=f,stderr=subprocess.STDOUT,env=env)
        folder=EX/i
        if folder.exists(): shutil.copyfile(log,folder/"train.log")
        need(code==0,f"Full training failed. See {log}")
        meta=read(folder/"metadata.json")
        step=2 if not ids else 3
        need(meta["total"]==meta["trainable"] and meta["changed"] and meta["end_step"]==step and meta["start_step"]==(0 if not ids else 2),"Incorrect parameter or step evidence")
        need(n==1 or meta["sharded"],"No FSDP")
        need((folder/f"saved-{step}.json").is_file() and (folder/"checkpoints"/str(step)/"train_state").is_dir(),"Checkpoint missing")
        with db(True) as c:
            collect(c,dict(id=i,config=read(folder/"config.json"),created=meta["started"],started=meta["started"],ended=meta["ended"],status="completed"))
        ids.append(i)
    r=read(P/"reports/capabilities.json")
    r[mode]=dict(status="PASS",batch=n,jobs=ids,fixture=True,trainable=meta["trainable"],sharded=len(meta["sharded"]))
    write(P/"reports/capabilities.json",r)
    print(mode,"PASS",ids)
    return True
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--gpus",type=int,choices=(1,2),required=True)
    ap.add_argument("--execute",action="store_true")
    args=ap.parse_args()
    if args.execute:
        lock=(D/"database/worker.lock").open("a")
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sys.exit(0 if test(args.gpus,not args.execute) else 2)
