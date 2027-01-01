"""Shape inspection only. Does not execute training or claim runtime support."""
from training.runner import *
def check(n):
    cfg={"name":"full_shape","mode":"full","fsdp":n,"batch":n,"lr":2.5e-5,"warmup":1000,"seed":42,"steps":3,"save":2}
    c=make(cfg)
    mesh=sharding.make_mesh(n)
    state,layout=train.init_train_state(c,jax.random.key(42),mesh,resume=True)
    leaves=jax.tree.leaves(state)
    memory=sum(x.size*x.dtype.itemsize for x in leaves)
    part=0
    per_device=0
    for x,sh in zip(leaves,jax.tree.leaves(layout),strict=True):
        per_device+=int(np.prod(sh.shard_shape(x.shape)))*x.dtype.itemsize
        if not sh.is_fully_replicated: part+=1
    total=sum(x.size for x in jax.tree.leaves(state.params))
    trainable=sum(x.size for x in jax.tree.leaves(state.params.filter(c.trainable_filter)))
    assert trainable==total and total>3_000_000_000
    return dict(fsdp_devices=n,total=total,trainable=trainable,state_bytes=memory,state_per_gpu=per_device,sharded_leaves=part,shape="PASS",training="BLOCKED",note="Abstract shapes only. Excludes activations, gradients and compiler buffers.")
n=len(jax.devices())
info=check(n)
dump(P/"reports"/f"full-shape-{n}.json",info)
print(info)
