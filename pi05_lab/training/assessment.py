"""Paired, read-only evaluation of frozen OpenPI checkpoints. No SDK."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from backend.core import D,EX,PRO,read,write,need

SEED=173
VERSION="g1-fixed-v1"
VIEWS=("base","left","right")

def manifest(ds,contract,root):
    meta=ds.meta["episodes"]
    split={s:[k for k in ds.indices[s] if k[1]==0] for s in ("train","validation")}
    for field in ("id","origin"):
        a,b=({meta[i].get(field) for i,_,_ in keys}-{None} for keys in split.values())
        need(not a&b,"Episode leakage")
    need(len(split["validation"])>=2,"Need two held-out episodes for image swaps")
    need(all(m["length"]>=50 for m in meta if m["split"]=="validation"),"Short validation episode")
    def anchors(keys):
        rows=[]
        for i,_,offset in keys:
            for start in sorted({0,(meta[i]["length"]-50)//2,meta[i]["length"]-50}):
                rows.append((i,start,offset+start))
        return rows
    val=anchors(split["validation"])
    train=anchors(split["train"][:len(split["validation"])])
    donors=[next(k for k in val[j+1:]+val[:j] if (meta[k[0]].get("origin") or meta[k[0]]["id"])!=(meta[q[0]].get("origin") or meta[q[0]]["id"])) for j,q in enumerate(val)]
    def digest(name):return hashlib.sha256((root/name).read_bytes()).hexdigest()
    spec=dict(protocol=VERSION,dataset=root.name,seed=SEED,horizon=50,views=ds.views,axes=ds.axes,
              names=contract.get("action_names"),units=contract.get("units"),norm=digest("assets/g1/norm_stats.json"),
              quality=digest("quality.json"),windows=val,train=train,donors=donors)
    spec["fingerprint"]=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    return spec

def columns(contract,dim):
    names=contract.get("action_names") or []
    units=contract.get("action_units") or []
    axes=(contract.get("axes") or {}).get("actions",list(range(dim)))
    out=[]
    for a in axes:
        name=names[a] if a<len(names) else f"axis_{a}"
        unit=units[a] if isinstance(units,list) and a<len(units) else None
        group=next((g for g in ["left_gripper","right_gripper","gripper","left_arm","right_arm","chassis","base"] if name.startswith(g)),name)
        if contract.get("format")=="mcap-left-position-v1" and contract.get("confirmed"):
            if group=="left_arm":unit="rad"
            if group=="left_gripper":unit="raw"
        out.append(dict(axis=a,name=name,group=group,unit=unit or f"axis_{a}"))
    return out

def stats(a):
    return dict(mae=float(a.mean()),p95=float(np.percentile(a,95)))

def summarize(pred,expert,cols):
    need(all(np.isfinite(x).all() and x.shape==expert.shape for x in pred.values()) and np.isfinite(expert).all(),"Invalid predictions")
    groups={}
    for j,col in enumerate(cols):
        groups.setdefault(col["group"]+" / "+col["unit"],[]).append(j)
    base=pred["normal"]
    error=abs(base-expert)
    out={}
    for name,idx in groups.items():
        e=error[:,:,idx]
        ablations={}
        for mode,y in pred.items():
            if mode=="normal":continue
            shift=abs(y-base)[:,:,idx]
            err=abs(y-expert)[:,:,idx]
            ablations[mode]=dict(change=stats(shift),error=stats(err),delta_mae=float(err.mean()-e.mean()),delta_p95=float(np.percentile(err,95)-np.percentile(e,95)))
        out[name]=dict(**stats(e),ablation=ablations,
            dimensions=[dict(**cols[j],**stats(error[:,:,j]),steps=[stats(t) for t in error[:,:,j].T]) for j in idx],
            steps=[stats(e[:,i]) for i in range(e.shape[1])])
    return out

def main(folder):
    from training.runner import make,Batches
    import jax
    from openpi.models import model
    from openpi.shared.nnx_utils import module_jit
    spec=read(folder/"spec.json")
    cfg=read(EX/spec["job"]/"config.json")
    cp=Path(spec["path"])
    root=PRO/cfg["dataset"]
    need((cp/"_CHECKPOINT_METADATA").is_file(),"Incomplete checkpoint")
    need(read(cp/"assets/g1/norm_stats.json")==read(root/"assets/g1/norm_stats.json")!=None,"Normalization mismatch")
    need(jax.default_backend()=="gpu" and len(jax.devices())==1,"Expected one CUDA device")
    ds=Batches(root,cfg["contract"],50)
    m=manifest(ds,cfg["contract"],root)
    write(folder/"manifest.json",m)
    net=make(cfg).model.load(model.restore_params(cp/"params"),remove_extra_params=False)
    net.eval()
    sample=module_jit(net.sample_actions)
    loss=module_jit(net.compute_loss)
    cols=columns(cfg["contract"],ds.meta["action_dim"])
    def batch(data):
        obs={k:v for k,v in data.items() if k!="actions"}
        return model.Observation.from_dict(jax.tree.map(lambda x:jax.device_put(np.expand_dims(x,0)),obs))
    def value(data,key):
        return float(np.asarray(loss(key,batch(data),jax.device_put(data["actions"][None]))).mean())
    def unscale(x):
        if ds.axes:return ds.unscale(x)[0]
        s=ds.stats["actions"]
        return (np.asarray(x)[0,:,:len(cols)]+1)/2*(s.q99-s.q01+1e-6)+s.q01
    train=[]
    val=[]
    targets=[]
    pred={}
    keys=list(zip(VIEWS,model.IMAGE_KEYS,strict=True))
    for j,k in enumerate(m["windows"]):
        write(folder/"progress.json",dict(completed=j,total=len(m["windows"])))
        key=jax.random.fold_in(jax.random.key(SEED),j)
        data=ds.item(k)
        if j<len(m["train"]):train.append(value(ds.item(m["train"][j]),key))
        val.append(value(data,key))
        targets.append(unscale(data["actions"][None]))
        donor=ds.item(m["donors"][j])
        variants={"normal":data}
        for label,view in keys:
            if not data["image_mask"][view]:continue
            variants["mask_"+label]=dict(data,image_mask={**data["image_mask"],view:np.bool_(False)},image={**data["image"],view:np.zeros_like(data["image"][view])})
            variants["swap_"+label]=dict(data,image={**data["image"],view:donor["image"][view]})
        variants["swap_all"]=dict(data,image=donor["image"])
        for label,obs in variants.items():
            pred.setdefault(label,[]).append(unscale(sample(key,batch(obs))))
    a,b=float(np.mean(train)),float(np.mean(val))
    result=dict(protocol=VERSION,fingerprint=m["fingerprint"],seed=SEED,count=len(val),train_count=len(train),train_eval_loss=a,validation_loss=b,gap=b-a,
        groups=summarize({k:np.stack(x) for k,x in pred.items()},np.stack(targets),cols))
    write(folder/"result.json",result)
    write(folder/"progress.json",dict(completed=len(val),total=len(val)))

if __name__=="__main__": main(Path(sys.argv[1]))


