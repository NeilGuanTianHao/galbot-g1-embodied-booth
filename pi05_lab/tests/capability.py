import json
from backend.core import *
r=read(P/"reports/capabilities.json",{})
for name,prefix,n in [("lora1","ftcheck",1),("lora2","dual",2)]:
    folders=[EX/(prefix+x) for x in ("01","02")]
    meta=[read(f/"metadata.json") for f in folders]
    for m in meta:
        assert m["changed"] and 0<m["trainable"]<m["total"] and (n==1 or m["sharded"])
    assert meta[1]["start_step"]==meta[0]["end_step"]==2 and meta[1]["end_step"]==3
    assert "RESTORED 2" in (folders[1]/"train.log").read_text()
    for f,k in zip(folders,[2,3]):
        assert (f/"checkpoints"/str(k)/"params").is_dir() and (f/"checkpoints"/str(k)/"train_state").is_dir()
    r[name]=dict(status="PASS",fixture=True,batch=n,trainable=meta[0]["trainable"],sharded=len(meta[0]["sharded"]),peak_bytes=meta[0]["peak_bytes"],jobs=[x.name for x in folders])
for n in [1,2]:
    r.setdefault("full"+str(n),dict(status="NOT TESTED",reason="需通过独占窗口验收"))
write(P/"reports/capabilities.json",r)
bootstrap()
print(r)
