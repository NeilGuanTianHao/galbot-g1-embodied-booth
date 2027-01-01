"""JAX finetuning using upstream init_train_state, train_step, Orbax and sharding."""
from pathlib import Path
import dataclasses, functools, hashlib, json, signal, sys, time, os, shutil
import jax, jax.numpy as jnp
import numpy as np
from flax import nnx
from scripts import train
from openpi.models.pi0_config import Pi0Config
from openpi.training import config, checkpoints, optimizer, sharding, weight_loaders
from training.data import Batches
from training.validation_metrics import normalized_mae, SCALE
from training.validation_guard import Guard, save_reasons
D=Path("/data/pi05-g1")
P=Path("/opt/pi05-g1")
stopping=False

def stop(*_):
    global stopping
    stopping=True
def dump(p,d):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False))
    tmp.replace(p)

def commit_checkpoint(folder,manager,state,data,done,reasons,decision):
    target=folder/"checkpoints"
    print("SAVING",done,reasons,flush=True)
    save_start=time.monotonic()
    checkpoints.save_state(manager,state,data,done)
    manager.wait_until_finished()
    if done not in manager.all_steps() or not (target/str(done)).is_dir():
        raise RuntimeError("Checkpoint uncommitted")
    saved=dict(step=done,seconds=time.monotonic()-save_start,time=time.time(),path=str(target/str(done)),
               reasons=reasons,validation_loss=decision["loss"] if decision else None)
    dump(folder/f"saved-{done}.json",saved)
    if "best" in reasons:
        dump(folder/"best.json",saved)
    print("SAVED",done,flush=True)
def make(cfg):
    if cfg.get("retention"):
        from training.rolling import validate,digest,require
        validate(cfg)
        # These pinned OpenPI implementations use nn.remat in the scanned Gemma and SigLIP blocks.
        import inspect
        from openpi.models import gemma,siglip,pi0
        for mod,expected in ((gemma,"7e42ada4ae7e9995f0ef3e33a0c224758323c2015e2d9d72ec15726a8a001d2a"),
                             (siglip,"14b4df0be280d5769fb0dc31a40cde27525dbb1980cc998c28475d62fa3cad32"),
                             (pi0,"24b32d7c6ed5e409459afa8ca5af96a4dae09c2dcdf48e828907e411f4f12342")):
            require(digest(Path(inspect.getfile(mod)))==expected,"Reverify BF16 and rematerialization before training")
    low=cfg["mode"]=="lora"
    model=Pi0Config(pi05=True,dtype=cfg.get("precision","bfloat16"),**({"paligemma_variant":"gemma_2b_lora","action_expert_variant":"gemma_300m_lora"} if low else {}))
    axes=cfg.get("contract",{}).get("axes")
    if axes:
        from training.masked import StudioConfig
        model=StudioConfig(**dataclasses.asdict(model),active=tuple(axes["actions"]))
    return config.TrainConfig(name="pi05_g1_"+cfg["mode"],exp_name=cfg["name"],model=model,
        freeze_filter=model.get_freeze_filter(),weight_loader=weight_loaders.CheckpointWeightLoader(str(D/"models/pi05_base/params")),
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=cfg["warmup"],peak_lr=cfg["lr"],decay_steps=cfg.get("decay_steps",max(30000,cfg["warmup"]+1)),decay_lr=cfg.get("decay_lr",2.5e-6)),
        optimizer=optimizer.AdamW(clip_gradient_norm=cfg.get("clip",1.0),weight_decay=cfg.get("weight_decay",optimizer.AdamW().weight_decay)),
        ema_decay=None if low or not cfg.get("ema",True) else cfg.get("ema_decay",.99),seed=cfg["seed"],batch_size=cfg["batch"],
        num_train_steps=cfg["steps"],save_interval=cfg["save"],fsdp_devices=cfg["fsdp"],keep_period=1,wandb_enabled=False)

def sample(params):
    leaves=jax.tree_util.tree_flatten_with_path(params)[0]
    vals={}
    for path,v in leaves:
        key=jax.tree_util.keystr(path)
        if "action_out_proj" in key or "lora" in key:
            vals[key]=hashlib.sha256(np.asarray(v).tobytes()).hexdigest()
    return vals

def main(folder,until):
    from training.gpu_sample import sample_memory
    with sample_memory() as sampled:
        run(folder,until,sampled)

def run(folder,until,sampled):
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    cfg=json.loads((folder/"config.json").read_text())
    c=make(cfg)
    if cfg.get("probe"):
        for device in jax.devices():
            for dt in (jnp.bfloat16,jnp.float16,jnp.float32):
                x=jax.device_put(np.ones((32,32),np.float32),device).astype(dt)
                if float((x@x)[0,0])!=32: raise ValueError("precision failure")
        dump(folder/"precision.json",dict(devices=[str(x) for x in jax.devices()],types=["bf16","fp16","fp32"],jax=jax.__version__))
    assert cfg["mode"] in ("lora","full") and jax.default_backend()=="gpu"
    assert len(cg:=jax.devices())==len(cfg["gpus"])==c.fsdp_devices and c.batch_size%len(cg)==0
    mesh=sharding.make_mesh(c.fsdp_devices)
    replicated=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec())
    data_shard=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    path=D/"datasets/processed"/cfg["dataset"]
    data=Batches(path,cfg["contract"],c.model.action_horizon)
    sweep=None
    if cfg.get("sampling_protocol"):
        from training.grasp_v2 import Sweep, VERSION, PROTOCOL, summarize
        if not (cfg["sampling_protocol"]==PROTOCOL and cfg["dataset"]==VERSION and
                c.batch_size==2 and len(cg)==2 and cfg["mode"]=="full"):
            raise ValueError("GRASP V2 protocol mismatch")
        sweep=Sweep(data,c.seed)
        print("GRASP V2 | shuffled windows without replacement | 4 anchors per episode",flush=True)
    print("Data ready",len(data.indices["train"]),len(data.indices["validation"]))
    if cfg["mode"]=="full":
        from training.bounded_io import install
        install()
        print("Full Orbax window 1 GiB; larger leaves transferred individually")
    resume=cfg.get("resume")
    target=folder/"checkpoints"
    manager,_=checkpoints.initialize_checkpoint_dir(target,keep_period=1,overwrite=False,resume=target.exists())
    roll=previous=None
    if cfg.get("retention"):
        from training.rolling import Rolling,read_resume
        if resume: previous=read_resume(cfg)
        roll=Rolling(folder,cfg,manager,lambda:stopping,previous)
        if not roll.inspect(): raise InterruptedError("Stopped before initialization")
        print("GUARD enabled",cfg["retention"],"EMA",c.ema_decay,"AdamW",c.optimizer,flush=True)
    rng,init=jax.random.split(jax.random.key(c.seed))
    print("Initializing",c.name,c.fsdp_devices,flush=True)
    state,shards=train.init_train_state(c,init,mesh,resume=bool(resume))
    if resume:
        src=D/"experiments"/resume["job"]/"checkpoints"
        if not (src/str(resume["step"])).is_dir(): raise ValueError("Missing resume step")
        reader=manager if src==target else checkpoints.initialize_checkpoint_dir(src,keep_period=1,overwrite=False,resume=True)[0]
        state=checkpoints.restore_state(reader,state,data,step=resume["step"])
        if int(state.step)!=resume["step"]: raise RuntimeError("Restored step mismatch")
        if reader!=manager: reader.close()
        if roll:
            for a,layout in zip(jax.tree.leaves(state),jax.tree.leaves(shards),strict=True):
                if not a.sharding.is_equivalent_to(layout,a.ndim):raise ValueError("Restored FSDP layout mismatch")
            if state.ema_params is None:raise ValueError("Missing restored EMA")
        print("RESTORED",int(state.step))
    jax.block_until_ready(state)
    start=int(state.step)
    paths=jax.tree_util.tree_flatten_with_path(state.params.filter(c.trainable_filter))[0]
    sizes={jax.tree_util.keystr(p):int(a.size) for p,a in paths}
    partitioned={jax.tree_util.keystr(p):str(a.sharding.spec) for p,a in jax.tree_util.tree_flatten_with_path(state.params)[0] if not a.sharding.is_fully_replicated}
    if len(cg)>1 and not partitioned: raise RuntimeError("No actual parameter sharding")
    total=sum(int(a.size) for a in jax.tree.leaves(state.params))
    if cfg["mode"]=="full": assert total==sum(sizes.values())
    else: assert sum(sizes.values())<total and any("lora" in k for k in sizes)
    meta=dict(axes=data.axes,total=total,trainable=sum(sizes.values()),trainable_leaves=sizes,sharded=partitioned,started=time.time(),start_step=start,
              openpi=(P/"reports/openpi-version.txt").read_text(),gpu=cfg["gpus"],jax=jax.__version__,model=dataclasses.asdict(c.model))
    dump(folder/"metadata.json",meta)
    print("trainable",meta["trainable"],"total",total,"partitioned",len(partitioned))
    before=sample(state.params)
    print("JIT",start)
    step_fn=jax.jit(functools.partial(train.train_step,c),in_shardings=(replicated,shards,data_shard),out_shardings=(shards,replicated),donate_argnums=(1,))
    def evaluate(params,batch):
        net=nnx.merge(state.model_def,params)
        net.eval()
        obs,act=batch
        key=jax.random.key(cfg.get("validation_seed",173))
        return net.compute_loss(key,obs,act,train=False).mean(-1),net.sample_actions(key,obs)
    evaluate=jax.jit(evaluate,in_shardings=(shards.params,data_shard))
    stop_at=until or c.num_train_steps
    if stop_at<=start: raise ValueError("No remaining steps")
    guard=Guard(cfg,previous["guard"] if previous else None)
    if previous:
        guard.train.extend(previous["train"])
        roll.publish()
    @jax.jit
    def all_finite(s):
        return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(s)]))
    reason="finished"
    progress=folder/"validation-progress.json"
    done=start
    for step in range(start,stop_at):
        if roll and not roll.poll():
            reason="manual"
            break
        t=time.monotonic()
        batch=data.batch(sweep.sample(step),data_shard) if sweep else data.train(step,c,data_shard)
        loaded=time.monotonic()-t
        with sharding.set_mesh(mesh): state,values=step_fn(rng,state,batch)
        jax.block_until_ready(values)
        done=int(state.step)
        record=dict(step=done,load_seconds=loaded,seconds=time.monotonic()-t,lr=float(c.lr_schedule.create()(step)),time=time.time(),**{k:float(v) for k,v in values.items()})
        if done!=step+1 or not all(np.isfinite(v) for v in record.values()): raise FloatingPointError("Non-finite train metrics or step mismatch")
        if done==start+1:
            after=sample(state.params)
            changed=[k for k in before if before[k]!=after[k]]
            if not changed or (cfg["mode"]=="lora" and not any("lora" in k for k in changed)): raise RuntimeError("No verified update")
            meta["changed"]=changed
            dump(folder/"metadata.json",meta)
        due=done%cfg["validation"]==0 or done==stop_at
        if due and not stopping:
            validation_start=time.monotonic()
            episodes=[]
            expected=(sum(len(keys) for split,_,keys in sweep.groups if split=="validation")
                      if sweep else sum(k[1]==0 for k in data.indices["validation"]))
            count=0
            running=0.
            def publish():
                dump(progress,dict(step=done,count=count,total=expected,mean=running/count if count else None))
            publish()
            batches=sweep.validation() if sweep else (("validation","start",a,b) for a,b in data.valid(len(cg)))
            for split,anchor,real,keys in batches:
                if stopping: break
                val=data.batch(keys,data_shard)
                with sharding.set_mesh(mesh):
                    loss,pred=evaluate(state.ema_params if state.ema_params is not None else state.params,val)
                error=abs(data.unscale(pred)-data.unscale(val[1]))
                scores=normalized_mae(data,pred,val[1])
                for j,(idx,_,_) in enumerate(real):
                    episodes.append(dict(episode=data.meta["episodes"][idx]["id"],validation_loss=float(loss[j]),mae=float(scores[j]),mae_space=SCALE,axis_mae=error[j].mean(0).tolist()))
                    if sweep:
                        episodes[-1].update(split=split,anchor=anchor,start=real[j][1],task=data.meta["episodes"][idx]["task"])
                    if split=="validation":
                        running+=float(loss[j])
                        count+=1
                if split=="validation": publish()
        if due and not stopping:
            if not count or count!=expected: raise ValueError("Incomplete validation")
            if not sweep:
                # Evaluate fixed training windows with the same parameters, key,
                # padding, device count and reduction as the validation pass.
                paired=[]
                starts=[k for k in data.indices["train"] if k[1]==0][:expected]
                for offset in range(0,len(starts),len(cg)):
                    if stopping:break
                    part=starts[offset:offset+len(cg)]
                    batch_keys=part+[part[-1]]*(len(cg)-len(part))
                    with sharding.set_mesh(mesh):
                        train_loss,_=evaluate(state.ema_params if state.ema_params is not None else state.params,data.batch(batch_keys,data_shard))
                    paired.extend(np.asarray(train_loss)[:len(part)].tolist())
                if paired and len(paired)==len(starts):
                    record["train_eval_loss"]=float(np.mean(paired))
                    record["train_eval_windows"]=len(paired)
            record["action_mae_space"]=SCALE
            record["validation_seconds"]=time.monotonic()-validation_start
            if sweep:
                record.update(summarize(episodes))
            else:
                record.update(validation_loss=float(np.mean([x["validation_loss"] for x in episodes])),action_mae=float(np.mean([x["mae"] for x in episodes])))
            if "train_eval_loss" in record:
                record["train_val_gap"]=record["validation_loss"]-record["train_eval_loss"]
                if not np.isfinite(record["train_val_gap"]):raise FloatingPointError("Invalid paired loss")
            dump(folder/"evaluation"/f"{done}.json",{"axes":data.axes,"sampling":cfg.get("sampling_protocol","first 50 frames per validation episode"),"episodes":episodes})
        decision=guard.observe(done,record["loss"],record.get("validation_loss"),record.get("train_eval_loss"))
        if decision:
            record["guard"]=decision
            if decision["warning"]: print("VALIDATION WARNING",done,decision["warning"],flush=True)
        import subprocess
        record["gpus"]=[[int(x) for x in line.split(",")] for line in subprocess.check_output(["nvidia-smi","--query-gpu=index,utilization.gpu,memory.used","--format=csv,noheader,nounits"],text=True).splitlines()]
        line=json.dumps(record,allow_nan=False)
        print(line)
        with (folder/"metrics.jsonl").open("a") as f: f.write(line+"\n")
        reasons=save_reasons(cfg,done,stop_at,decision,stopping)
        if roll:
            if decision:
                if not bool(all_finite(state)):raise FloatingPointError("Non-finite params, EMA or optimizer state")
                roll.save(state,data,done,decision,guard)
                if stopping and "early_stop" in reasons:raise InterruptedError("Interrupted while committing validation")
        elif reasons:
            if shutil.disk_usage(target.resolve()).free<(60 if cfg["mode"]=="full" else 22)*2**30: raise RuntimeError("Checkpoint disk budget")
            commit_checkpoint(folder,manager,state,data,done,reasons,decision)
        if stopping:
            reason="manual"
            break
        if "early_stop" in reasons:
            reason="early_stop"
            print("EARLY STOP",done,"best",decision["best_step"],flush=True)
            break
    manager.close()
    if roll:roll.publish(final=True)
    peaks=[(d.memory_stats() or {}).get("peak_bytes_in_use") for d in cg]
    source="JAX peak_bytes_in_use"
    if not all(peaks):
        if len(cg)==1 and sampled[0]:
            peaks=sampled.copy()
            source="nvidia-smi process memory sampled at 100 ms"
        else:
            source="not available"
    meta.update(ended=time.time(),end_step=done,peak_bytes=peaks,peak_source=source,stop_reason=reason,
                validation_guard=guard.last)
    dump(folder/"metadata.json",meta)
    print("STOPPED" if reason!="finished" else "FINISHED",done)
if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 0)
