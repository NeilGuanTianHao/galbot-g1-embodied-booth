import json, sys, time, subprocess, pathlib, os
import jax, jax.numpy as jnp, numpy as np
from jax.sharding import NamedSharding, Mesh, PartitionSpec as S
out=pathlib.Path("/opt/pi05-g1/reports")
gpus=jax.devices()
assert jax.default_backend()=="gpu" and all(d.platform=="gpu" for d in gpus),gpus
mode=sys.argv[1]
r={"mode":mode,"jax":jax.__version__,"devices":[str(d) for d in gpus],"cuda":gpus[0].client.platform_version,"time":time.time()}
print(r,flush=True)
if mode=="jax":
 assert len(gpus)==2
 a=np.random.RandomState(42).randn(1024,1024).astype("float32")
 b=np.eye(1024,dtype="float32")*2
 def bench(x,y):
  mul=jax.jit(lambda p,q:jnp.matmul(p,q,precision=jax.lax.Precision.HIGHEST))
  z=mul(x,y).block_until_ready()
  start=time.monotonic()
  for _ in range(20): z=mul(x,y).block_until_ready()
  sec=(time.monotonic()-start)/20
  np.testing.assert_allclose(np.asarray(z),a*2,atol=1e-5)
  return {"seconds":sec,"gflops":2*1024**3/sec/1e9,"sharding":str(z.sharding)}
 for d in gpus: r[str(d)]=bench(jax.device_put(a,d),jax.device_put(b,d))
 mesh=Mesh(np.array(gpus),("fsdp",))
 r["dual"]=bench(jax.device_put(a,NamedSharding(mesh,S(None,"fsdp"))),jax.device_put(b,NamedSharding(mesh,S("fsdp",None))))
 v=jax.pmap(lambda x:jax.lax.psum(x,"i"),axis_name="i")(jnp.array([1,2]))
 np.testing.assert_array_equal(np.asarray(v),[3,3])
 r["psum"]=np.asarray(v).tolist()
else:
 assert (out/"base-verified.json").exists()
 from openpi.training import config
 from openpi.policies import policy_config,aloha_policy
 c=config.get_config("pi05_aloha")
 policy=policy_config.create_trained_policy(c,"/data/pi05-g1/models/pi05_base")
 np.random.seed(42)
 sample=aloha_policy.make_aloha_example()
 start=time.monotonic()
 value=policy.infer(sample)["actions"]
 assert value.shape==(50,14) and np.isfinite(value).all()
 r.update(input="official ALOHA fixture only",output=list(value.shape),seconds=time.monotonic()-start)
r["peak_bytes"]=[d.memory_stats().get("peak_bytes_in_use") for d in gpus]
r["status"]="PASS"
print(json.dumps(r,indent=2))
(out/(mode+".json")).write_text(json.dumps(r,indent=2))
