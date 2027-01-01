import sys, json, os, random, shutil, re
from pathlib import Path
import numpy as np
from adapters.sources import load
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from openpi.shared import normalize

def alignment(e,times,fps):
    """Validate supplied clocks in seconds in the same timebase. No implicit shift."""
    residuals={}
    for key,clock in e.get("clocks",{}).items():
        if key not in ("state","actions") and key not in e["images"]:
            raise ValueError("Unmapped timestamp channel")
        arr=np.asarray(clock,float)
        if arr.shape!=times.shape or not np.isfinite(arr).all() or np.any(np.diff(arr)<=0):
            raise ValueError("Invalid channel timestamps")
        error=float(np.max(np.abs(arr-times)))
        if error>.5/fps: raise ValueError("Channel timestamp drift exceeds half a frame")
        residuals[key]=error
    return residuals

def convert(src,dest,limit=0,review=None):
    if review:
        from backend import mcap_rules
        if review["contract"].get("format")==mcap_rules.FORMAT:
            from adapters.mcap_publish import reviewed
            FIELDS=mcap_rules.FIELDS
            source="Galbot G1 MCAP · Data Studio"
        else:
            from adapters.studio import reviewed,FIELDS
            source="EBP v3.0 · Data Studio"
        episodes=reviewed(src,review)
        meta=dict(fps=review["fps"],state_names=FIELDS,action_names=FIELDS,robot="galbot_g1",source=source,
                  axes=review["contract"]["axes"],build=review["id"],fixture=review.get("fixture",False))
    else: meta,episodes=load(src,limit)
    fps=meta["fps"]
    if int(fps)!=fps or not 0<fps<=240: raise ValueError("Invalid fps")
    dest.mkdir(parents=True,exist_ok=False)
    ds=None
    info=[]
    series=[]
    state_names=meta["state_names"]
    action_names=meta["action_names"]
    for e in episodes:
        a=np.asarray(e["actions"],np.float32)
        s=np.asarray(e["state"],np.float32)
        times=np.asarray(e["time"],float)
        n=len(s)
        if n<2 or s.ndim!=2 or a.ndim!=2 or len(a)!=n or times.shape!=(n,) or len(e["tasks"])!=n: raise ValueError("Misaligned episode")
        if max(a.shape[1],s.shape[1])>32: raise ValueError("Over 32 dimensions. Extend projection layers and revalidate before training.")
        if not all(np.isfinite(v).all() for v in (a,s,times)): raise ValueError("NaN/Inf")
        if np.max(abs(np.diff(times)-1/fps))>0.001 or np.any(np.diff(times)<=0): raise ValueError("Timestamp discontinuity")
        if not all(isinstance(t,str) and t.strip() for t in e["tasks"]): raise ValueError("Missing task")
        if not e["images"]: raise ValueError("Missing views")
        if any(not re.fullmatch(r"[\w][\w. -]{0,199}",k) for k in e["images"]): raise ValueError("Invalid camera key")
        if min(s.shape[1],a.shape[1])==0: raise ValueError("Empty vector")
        if e.get("success") is not None and type(e["success"]) is not bool: raise ValueError("Success must be boolean or null")
        if not e["id"].strip() or e["id"]=="None": raise ValueError("Missing episode id")
        if e.get("batch") is not None and not str(e["batch"]).strip(): raise ValueError("Empty collection batch")
        residuals=e["alignment_errors"] if review and review["contract"].get("format")==mcap_rules.FORMAT else alignment(e,times,fps)
        for arr,fields in [(a,action_names),(s,state_names)]:
            if fields and (len(fields)!=arr.shape[1] or len(set(fields))!=len(fields)): raise ValueError("Inconsistent fields")
            for j,key in enumerate(fields):
                if key.endswith(".qx"):
                    if [x.rsplit(".",1)[-1] for x in fields[j:j+4]]!=["qx","qy","qz","qw"] or np.max(abs(np.linalg.norm(arr[:,j:j+4],axis=1)-1))>.05: raise ValueError("Invalid quaternion")
        if ds is None:
            cams=list(e["images"])
            if any(k in ["observation.state","action","task","timestamp","index","frame_index","episode_index","task_index"] for k in cams): raise ValueError("Invalid camera key")
            features={k:{"dtype":"image","shape":(224,224,3),"names":["height","width","channels"]} for k in cams}
            for key,arr,fields in [("observation.state",s,state_names),("action",a,action_names)]:
                features[key]={"dtype":"float32","shape":(arr.shape[1],),"names":fields or None}
            ds=LeRobotDataset.create("pi05/local",root=dest/"lerobot",fps=int(fps),robot_type=meta.get("robot","galbot_g1"),features=features,use_videos=False)
        if set(cams)!=set(e["images"]): raise ValueError("Inconsistent views")
        if shutil.disk_usage(dest).free < n*len(cams)*224*224*6+10*2**30: raise ValueError("Disk budget")
        for idx in range(n):
            image={k:next(v) for k,v in e["images"].items()}
            ds.add_frame({"observation.state":s[idx],"action":a[idx],"task":e["tasks"][idx],**image})
            if idx==0:
                from PIL import Image
                for j,k in enumerate(cams): Image.fromarray(image[k]).save(dest/f"ep{len(info)}-cam{j}.jpg")
        for it in e["images"].values():
            if next(it,None) is not None: raise ValueError("Extra frames")
        ds.save_episode()
        delta=np.abs(np.diff(a,axis=0))
        med=np.median(delta,axis=0)
        spikes=int(np.sum(delta>med+12*np.maximum(np.median(np.abs(delta-med),axis=0),1e-5)))
        info.append(dict(id=e["id"],origin=e.get("origin",e["id"]),max_clock_error_s=residuals,batch=e.get("batch"),length=n,task=e["tasks"][0],success=e.get("success"),outlier_candidates=spikes))
        np.savez(dest/f"ep{len(info)-1}.npz",actions=a,state=s,timestamp=times)
        series.append((s,a))
        print("converted",len(info),n,flush=True)
    if not info or len({i["id"] for i in info})!=len(info): raise ValueError("Absent or duplicate episodes")
    groups=[x.get("batch") for x in info]
    if None in groups and any(g is not None for g in groups): raise ValueError("Partial batch labels")
    if None in groups or len(set(groups))<2: groups=[x["origin"] for x in info]
    if review and len(set(groups))<2: raise ValueError("Need at least two independent episodes")
    keys=sorted(set(groups),key=str)
    random.Random(42).shuffle(keys)
    val=set(keys[:max(1,round(.1*len(keys)))]) if len(keys)>1 else set()
    for e,g in zip(info,groups): e["split"]="validation" if g in val else "train"
    if review and review["contract"].get("format")==mcap_rules.FORMAT:
        tasks={e["task"] for e in info}
        # Each capture batch may contain only one object. Cover every task in validation.
        if len(tasks)>1 and len({e["task"] for e in info if e["split"]=="validation"})<len(tasks):
            origins={}
            for e in info:
                origins.setdefault(e["origin"],set()).add(e["task"])
            if all(len(v)==1 for v in origins.values()):
                rng=random.Random(42)
                held=set()
                for task in sorted(tasks):
                    pool=sorted(k for k,v in origins.items() if task in v)
                    rng.shuffle(pool)
                    if len(pool)>1:
                        held.update(pool[:max(1,round(.1*len(pool)))])
                if held:
                    for e in info:
                        e["split"]="validation" if e["origin"] in held else "train"
                    meta["split_method"]="stratified_by_task_whole_episode_seed42"
    stats={}
    for i,name in enumerate(["state","actions"]):
        arr=np.concatenate([s[i] for s,e in zip(series,info) if e["split"]=="train"])
        if review:
            keep=np.zeros(arr.shape[1],bool)
            keep[meta["axes"][name]]=True
            arr[:,~keep]=0  # Excluded from statistics. Never sent as physical targets.
        stats[name]=normalize.NormStats(mean=arr.mean(0),std=arr.std(0),q01=np.quantile(arr,.01,axis=0),q99=np.quantile(arr,.99,axis=0))
    normalize.save(dest/"assets/g1",stats)
    reader=LeRobotDataset("pi05/local",root=dest/"lerobot",video_backend="pyav")
    assert reader.num_frames==sum(x["length"] for x in info)
    for pos in (0,len(reader)-1):
        row=reader[pos]
        np.testing.assert_allclose(row["action"].numpy(),series[0 if pos==0 else -1][1][0 if pos==0 else -1])
        assert all(tuple(row[k].shape)==(3,224,224) for k in cams)
    meta.pop("episodes",None)
    report=dict(source=meta,episodes=info,cameras=cams,frames=len(reader),fps=fps,state_dim=s.shape[-1],action_dim=a.shape[-1],sample_only=bool(limit),format="v2.1",checks="PASS",split_seed=42,missing_success=sum(e["success"] is None for e in info))
    (dest/"quality.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))
    print("PASS",len(reader),"frames",cams)
if __name__=="__main__":
    convert(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 0)
