"""Verify both directions with stock Orbax, including multiple simultaneous item trees."""
import sys,tempfile
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import orbax.checkpoint as ocp
from orbax.checkpoint import type_handlers as th
from training.bounded_io import install
stock=th.get_type_handler(jax.Array)
mesh=jax.sharding.Mesh(np.array(jax.devices()),("fsdp",))
shard=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec("fsdp",None))
a={str(i):jax.device_put(np.full((64,80),i,np.float32),shard) for i in range(9)}
data={"params":a,"train_state":{"step":jnp.array(3),"opt":(a,a)}}
def toggle(enabled):
    if enabled: install(22000)
    else: th.register_type_handler(jax.Array,stock,override=True)
def manager(p):
    return ocp.CheckpointManager(p,item_handlers={k:ocp.PyTreeCheckpointHandler() for k in data},options=ocp.CheckpointManagerOptions(create=False))
with tempfile.TemporaryDirectory() as root:
    for step in (1,2):
        toggle(step==1)
        with manager(Path(root)) as m:
            assert m.save(step,items=data)
            m.wait_until_finished()
        toggle(step==2)
        with manager(Path(root)) as m:
            actual=m.restore(step,items=data)
        for k,v in data.items():
            assert jax.tree.structure(actual[k])==jax.tree.structure(v)
            for x,y in zip(jax.tree.leaves(actual[k]),jax.tree.leaves(v),strict=True):
                np.testing.assert_array_equal(x,y)
        print("PASS",step,len(jax.devices()),jax.default_backend())
