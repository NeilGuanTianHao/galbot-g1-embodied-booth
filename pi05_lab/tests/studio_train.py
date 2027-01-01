"""Masked training qualification. Run on the isolated synthetic v3 test fixture only."""
import sys
from backend.core import *
ID="studio-fixture-v11"

def build(inbox):
    from adapters.studio import inspect,FIELDS
    from adapters.convert import convert
    import numpy as np
    root=next(inbox.glob("*/snapshot.json")).parent
    m=inspect(root)
    assert m["session"]=="fixture" and m["repo"]=="fixture/plush"
    assert len(m["episodes"])==3 and m["episodes"][2]["errors"]
    views=dict(zip(("base","left","right"),["observation.images."+k for k in ("head","left_hand","right_hand")]))
    axes={"state":list(range(7))+[14,15],"actions":list(range(7))+[14]}
    contract=dict(views=views,axes=axes,state_names=FIELDS,action_names=FIELDS,control="synthetic",
                  units="synthetic",sync="index",gripper="fixture",frame="fixture",source="studio fixture only")
    items=[dict(snapshot=m["id"],episode=e,origin="mock-"+str(e["index"]),session="fixture",
                review=dict(segments=[dict(start=2,end=64)],task="Fixture only. Move synthetic marker.",result="success")) for e in m["episodes"][:2]]
    out=PRO/ID
    plan=dict(id=ID,fps=m["fps"],contract=contract,fixture=True,items=items)
    convert(inbox,out,review=plan)
    write(out/"review.json",plan)
    from openpi.shared import normalize
    from training.data import Batches
    data=Batches(out,contract,50)
    sample=data.item(data.indices["train"][0])
    assert sample["actions"].shape==(50,32)
    assert not sample["actions"][:,7:14].any() and not sample["state"][7:14].any()
    assert np.load(out/"ep0.npz")["actions"][0,7]>.5
    assert not normalize.load(out/"assets/g1")["actions"].q99[7:14].any()
    with db(True) as c:
        register(c,ID,"fixture","Data Studio · G1 Body Mask · Synthetic")
        put(c,"versions",dict(get(c,"versions",ID),contract=contract))
    print("PASS raw, crop, alignment, norm, token input, action mask")

def submit(mode,n):
    from backend.worker import capacity
    assert mode in ("lora","full") and n in (1,2)
    with db(True) as c:
        need(not any(t["status"] in ("running","queued") for t in rows(c,"tasks",100000)), "worker busy")
        ds=get(c,"versions",ID)
        assert ds["kind"]=="fixture" and ds["quality"]["source"]["fixture"]
        i=uid()
        cfg=dict(name=f"Studio Mask · {mode} · {n} GPU · Fixture",mode=mode,gpus=list(range(n)),fsdp=n,batch=n,
                 dataset=ID,lr=2.5e-5,steps=2,save=2,validation=2,warmup=1000,seed=42,fixture=True,contract=ds["contract"])
        dest=Path("/data2/pi05-g1/full-tests")/i
        if mode=="full": cfg["qualification_dir"]=str(dest)
        capacity(cfg)
        folder=EX/i
        (folder/"evaluation").mkdir(parents=True)
        if mode=="full":
            dest.mkdir()
            (folder/"checkpoints").symlink_to(dest,target_is_directory=True)
        write(folder/"config.json",cfg)
        collect(c,dict(id=i,config=cfg,status="queued"))
        queue(c,"train",i)
    print(i)
if __name__=="__main__":
    if sys.argv[1]=="build": build(Path(sys.argv[2]))
    else: submit(sys.argv[1],int(sys.argv[2]))
