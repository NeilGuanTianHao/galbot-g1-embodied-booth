"""OpenPI and Orbax on two logical CPU devices. Only runs in a private temp tree."""
import dataclasses
import tempfile
import os
from pathlib import Path
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from openpi.training import utils, checkpoints, optimizer
from backend import core
from training import rolling as r
from training.validation_guard import Guard


def main():
    assert jax.default_backend()=="cpu" and len(jax.devices())==2
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        core.DB=root/"lab.sqlite"
        core.EX=r.EX=root/"experiments"
        r.ROOT=root/"studio"
        r.GIB=1024
        core.init()
        cfg=dict(r.BASELINE,contract=dict(axes={k:list(range(8)) for k in ["state","actions"]}),manifest_sha256="cpu")
        job=r.DRAFT
        folder=r.EX/job
        folder.mkdir(parents=True)
        target=r.ROOT/job
        target.mkdir(parents=True)
        (folder/"checkpoints").symlink_to(target)
        with core.db(True) as c:
            core.put(c,"jobs",dict(id=job,status="running",config=cfg))
        from training.bounded_io import install
        install()
        manager,_=checkpoints.initialize_checkpoint_dir(folder/"checkpoints",keep_period=1,overwrite=False,resume=True)
        model=nnx.Linear(8,8,rngs=nnx.Rngs(1))
        graph,params=nnx.split(model)
        mesh=jax.sharding.Mesh(np.array(jax.devices()),("fsdp",))
        dist=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec("fsdp"))
        params=jax.tree.map(lambda v:jax.device_put(v,dist),params)
        schedule=optimizer.CosineDecaySchedule(warmup_steps=500,peak_lr=1.25e-5,decay_steps=19737,decay_lr=1.25e-6).create()
        tx=optimizer.AdamW(weight_decay=.01).create(schedule)
        state=utils.TrainState(step=jnp.asarray(0),params=params,model_def=graph,tx=tx,
              opt_state=tx.init(params),ema_decay=.99,ema_params=params)
        data=SimpleNamespace(data_config=lambda:SimpleNamespace(norm_stats=None))
        g=Guard(cfg)
        keep=r.Rolling(folder,cfg,manager,lambda:False)
        for n,value in enumerate([.11,.24,.10,.2,.215,.1999,.22,.23,.3],1):
            step=n*250
            d=g.observe(step,.3/n,value,.4/n)
            # Synthetic scalar counters stand in for completed updates. No training.
            s=state.replace(step=jnp.asarray(step),opt_state=jax.tree.map(lambda x:jnp.asarray(step,dtype=x.dtype) if x.ndim==0 else x,state.opt_state))
            keep.save(s,data,step,d,g)
            with core.db(True) as c:core.collect(c,core.get(c,"jobs",job))
            assert len(manager.all_steps())<=5
            if step==2000:
                assert d["stale"]==4
                restored=r.read_resume(dict(cfg,resume=dict(job=job,step=step)))
                g=Guard(cfg,restored["guard"])
                g.train.extend(restored["train"])
                state2=checkpoints.restore_state(manager,state,data,step=step)
                assert int(state2.step)==step and state2.ema_params is not None
                assert all(x.sharding.is_equivalent_to(dist,x.ndim) for x in jax.tree.leaves(state2.params))
                assert jax.tree_util.tree_all(jax.tree.map(jnp.array_equal,s,state2))
        assert g.last["early_stop"] and g.last["stale"]==5
        assert sorted(manager.all_steps())==[250,750,1000,1500,2000]
        keep.publish(True)
        with core.db(True) as c:
            core.collect(c,core.get(c,"jobs",job))
            assert sorted(m["step"] for m in core.rows(c,"models"))==[250,750,1000,1500,2000]
        assert core.read(folder/"deployment-candidate.json")["step"]==750
        (target/"1000"/".keep").touch()
        assert keep.prune(keep.items+[dict(job=job,step=2500,validation_loss=.9,reasons=["periodic"])],True) is None
        print("PASS two CPU shards, live weights + EMA + AdamW + scheduler + patience resume + dedup + protected + candidate")
        # A write fault must never retire existing verified data.
        from unittest.mock import patch
        (target/"1000"/".keep").unlink()
        d=dict(loss=.4)
        try:
            with patch.object(checkpoints,"save_state",side_effect=OSError("fixture write failure")):
                keep.save(state,data,2500,d,SimpleNamespace(last=dict(step=2500),train=[]))
            raise AssertionError("write error ignored")
        except OSError:pass
        assert sorted(manager.all_steps())==[250,750,1000,1500,2000]
        manager.close()
        (target/"2000"/"assets/lab_state.json").write_text("{}")
        try:
            r.read_resume(dict(cfg,resume=dict(job=job,step=2000)))
            raise AssertionError("corruption ignored")
        except ValueError as exc:assert "checksum" in str(exc)
        print("PASS failed writer retained old checkpoints, corrupted resume rejected")

if __name__=="__main__":
    main()
