"""GRASP V1: paired three-prompt CPU inference on one closed G1 observation."""
import hashlib
import itertools
import json
import os
import sys
import time

from backend.core import D, EX, PRO, db, get, need, read, write
from backend.mcap_rules import CAMERAS
from grasp_v1_eval import JOB, VERSION
from put_snapshot import capture

TOYS = ("blue cow", "red tiger", "yellow chick")


def run(folder):
    import numpy as np
    spec=read(folder/"spec.json")
    need(spec==dict(step=59211,skill="GRASP",readonly=True,source="cpu_snapshot"),"Wrong test")
    need(read(folder/"closed.json")["code"]==0,"Observation is not closed")
    with db() as conn:
        row=get(conn,"models",f"{JOB}-59211")
        need(row["dataset"]==VERSION and not row["archived"],"Model not available")
    cfg=read(EX/JOB/"config.json")
    root=PRO/VERSION
    cp=EX/JOB/"checkpoints"/"59211"
    need(cfg["mode"]=="full" and not cfg["fixture"] and cfg["dataset"]==VERSION and cfg.get("ema",True),"Config")
    need(cfg["contract"]["views"]==CAMERAS,"Camera mapping")
    need(read(cp/"assets/g1/norm_stats.json")==read(root/"assets/g1/norm_stats.json")!=None,"Statistics")
    need(hashlib.sha256((root/"SHA256SUMS").read_bytes()).hexdigest()==cfg["manifest_sha256"],"Manifest")
    views=("base","left","right")
    with np.load(folder/"input.npz",allow_pickle=False) as src:
        meta=json.loads(str(src["meta"]))
        frames=[src[name].copy() for name in views]
    need(meta==read(folder/"frame.json") and meta["device"]=="G1","Frame mismatch")
    need(0<=meta["skew"]<=20 and 0<=meta["joint_skew"]<=12,"Timing mismatch")
    need(all(f.shape==(224,224,3) and f.dtype==np.uint8 and f.std()>1 for f in frames),"Invalid camera")
    print("Captured",meta["frame"],meta["skew"],meta["joint_skew"],flush=True)
    import jax
    from training.g1_preview import Preview
    from training.put_guard import evaluate, sdk_state
    from training.runner import make,Batches
    from openpi import transforms
    from openpi.models import model
    from openpi.shared.nnx_utils import module_jit
    need(jax.default_backend()=="cpu","CPU only")
    ds=Batches(root,cfg["contract"],50)
    need(ds.axes==dict(state=list(range(8)),actions=list(range(8))),"Mask")
    print("Loading",JOB,59211,flush=True)
    net=make(cfg).model.load(model.restore_params(cp/"params"),remove_extra_params=False)
    net.eval()
    sample=module_jit(net.sample_actions)
    preview=Preview()
    state=sdk_state(meta["state"]).astype(np.float32)
    digest=lambda: hashlib.sha256(b"".join(f.tobytes() for f in frames)+state.tobytes()).hexdigest()
    fingerprint=digest()
    result=dict(job=JOB,dataset=VERSION,step=59211,seed=173,frame=meta["frame"],clock=str(meta["clock"]["base"]),
                skew=meta["skew"],joint_skew=meta["joint_skew"],input_sha256=fingerprint,execution=False,
                backend="CPU",width_mm=float(state[7]),predictions={},comparison=[])
    paths={}
    for toy in TOYS:
        prompt=f"Grasp the {toy} with the left hand."
        beginnings=[]
        for i,ep in enumerate(ds.meta["episodes"]):
            if ep["split"]=="train" and ep["task"]==prompt:
                with np.load(root/f"ep{i}.npz",allow_pickle=False) as data:
                    beginnings.append(data["state"][0,:7])
        need(len(beginnings)>2,"Missing task")
        starts=np.asarray(beginnings,dtype=float)
        d=abs(starts[:,None]-starts[None]).max(axis=-1)
        np.fill_diagonal(d,np.inf)
        ref=(starts,float(np.percentile(d.min(axis=1),95)))
        images=dict(zip(model.IMAGE_KEYS,[x.copy() for x in frames],strict=True))
        obs=dict(image=images,image_mask={k:np.bool_(True) for k in images},state=state.copy(),prompt=prompt)
        data=transforms.PadStatesAndActions(32)(ds.tokenize(transforms.Normalize(ds.stats,use_quantiles=True)(obs)))
        inp=model.Observation.from_dict(jax.tree.map(lambda x:jax.device_put(np.expand_dims(x,0)),data))
        t=time.monotonic()
        y=np.asarray(sample(jax.random.key(173),inp))
        elapsed=time.monotonic()-t
        need(y.shape==(1,50,32) and not y[...,8:].any() and np.isfinite(y).all(),"Output")
        pred=ds.unscale(y[0])
        need(pred.shape==(50,8) and np.isfinite(pred).all() and digest()==fingerprint,"Paired input")
        sim=preview.check(meta["pose"],pred)
        record=dict(frame=meta["frame"],clock=result["clock"],state=state.tolist(),action=pred.tolist(),sim=sim)
        g=evaluate(preview,ref,meta,record)
        paths[toy]=pred
        closing=np.flatnonzero(pred[:,7]<50)
        summary=dict(prompt=prompt,seconds=elapsed,peak=sim["peak_rad_s"],limited=g["sim"]["peak_rad_s"],
                     contacts=len(sim["contacts"]),angles=sim["angles"],grip_out=g["clipped"],
                     grip_range=[float(pred[:,7].min()),float(pred[:,7].max())],
                     below50=int(closing[0])+1 if len(closing) else None,
                     start=g["start_distance"],p95=g["start_p95"],flags=g["flags"],
                     first_max=float(abs(pred[0,:7]-state[:7]).max()),end_error=g["end_error"])
        result["predictions"][toy]=summary
        write(folder/(toy.replace(" ","-")+".json"),dict(**record,guard=g,summary=summary,input_sha256=fingerprint))
        print(json.dumps(summary),flush=True)
    for a,b in itertools.combinations(TOYS,2):
        diff=abs(paths[a]-paths[b])
        result["comparison"].append(dict(pair=[a,b],arm_mae=float(diff[:,:7].mean()),arm_max=float(diff[:,:7].max()),
                                         gripper_mae=float(diff[:,7].mean())))
    write(folder/"comparison.json",result)
    print("PASS",fingerprint,flush=True)


if __name__=="__main__":
    import psutil
    import re
    need(os.environ.get("JAX_PLATFORMS")=="cpu" and os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    need(psutil.virtual_memory().available>32*2**30,"Host memory")
    if len(sys.argv)==1:
        run(capture(grasp=True))
    else:
        need(len(sys.argv)==2 and re.fullmatch("[0-9a-f]{32}",sys.argv[1]),"Expected snapshot ID")
        run(D/"runtime"/sys.argv[1])
