"""Deliberately constrain the allocator of a child on idle GPU 0; never consume all device memory."""
from pathlib import Path
import os,sys,sqlite3
from backend import core
from backend.autoprobe import process
from backend.worker import T
if __name__=="__main__":
    root=Path(sys.argv[1])
    assert root.is_dir() and not any(g['processes'] for g in core.gpu())
    with core.db() as c:assert not any(t['status'] in ('queued','running') for t in core.rows(c,'tasks',-1))
    core.DB=root/'oom.sqlite'
    core.init()
    key=core.uid()
    with core.db(True) as c:core.put(c,"autoconfig",dict(status="running",id=key))
    env=dict(os.environ,JAX_PLATFORMS="cuda",CUDA_VISIBLE_DEVICES="0",XLA_PYTHON_CLIENT_MEM_FRACTION=".002")
    try:
        process(key,[T,"-c","import jax.numpy as j; j.ones((134217728,),j.float32).block_until_ready()"],
                env,root/'oom-jax.log',120,[0],{0:0})
    except MemoryError:
        print('PASS isolated OOM classified',flush=True)
    else:raise AssertionError("Allocator limit did not trigger OOM")
    assert not any(g["processes"] for g in core.gpu())
    process(key,[T,"-c","import jax,jax.numpy as j; a=j.ones((512,512)); assert jax.default_backend()=='gpu' and float((a@a)[0,0])==512"],
            dict(env,XLA_PYTHON_CLIENT_MEM_FRACTION=".04"),root/'recovery-jax.log',90,[0],{0:0})
    print("PASS GPU computation after OOM")
