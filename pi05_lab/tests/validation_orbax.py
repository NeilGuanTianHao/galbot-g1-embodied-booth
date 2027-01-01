"""CPU-only integration. Small in-memory trees, no model or optimizer training."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import optax
from flax import nnx
from openpi.training import utils, checkpoints
from training.runner import commit_checkpoint
from training.validation_guard import Guard, save_reasons


def check(ema):
    assert jax.default_backend()=="cpu"
    model=nnx.Linear(2,2,rngs=nnx.Rngs(0))
    graph,params=nnx.split(model)
    tx=optax.adam(.001)
    state=utils.TrainState(step=jnp.asarray(0),params=params,model_def=graph,tx=tx,
                          opt_state=tx.init(params),ema_decay=.99 if ema else None,
                          ema_params=params if ema else None)
    data=SimpleNamespace(data_config=lambda:SimpleNamespace(norm_stats=None))
    cfg=dict(steps=9,save=6,validation=1,early_stopping=True,save_best=True)
    g=Guard(cfg)
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        manager,_=checkpoints.initialize_checkpoint_dir(folder/"checkpoints",keep_period=1,overwrite=False,resume=False)
        for step,val in enumerate([.6,.4,.45,.5,.55],1):
            d=g.observe(step,1/step,val)
            reasons=save_reasons(cfg,step,9,d,False)
            if reasons:
                commit_checkpoint(folder,manager,state.replace(step=jnp.asarray(step)),data,step,reasons,d)
            if "early_stop" in reasons: break
        assert step==5 and d["early_stop"]
        assert sorted(manager.all_steps())==[1,2,5]
        assert json.loads((folder/"best.json").read_text())["step"]==2
        for n in (2,5):
            restored=checkpoints.restore_state(manager,state,data,step=n)
            assert int(restored.step)==n and (restored.ema_params is not None)==ema
            assert jax.tree_util.tree_all(jax.tree.map(jnp.array_equal,state.params,restored.params))
        manager.close()
        print("PASS CPU Orbax best + stop + restore, EMA",ema)

if __name__=="__main__":
    check(False)
    check(True)
