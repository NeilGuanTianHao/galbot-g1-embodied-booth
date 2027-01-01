"""Run CPU-only conversion and negative data checks in disposable directories."""
import tempfile, json, os
from pathlib import Path
import numpy as np
from adapters.convert import convert, alignment
from backend.core import P, D, read, write
from readback import verify
assert os.environ["CUDA_VISIBLE_DEVICES"]==""
result={"rejected":[]}
def reject(name,func):
    try: func()
    except ValueError as e:
        print(name,e)
        result["rejected"].append({"case":name,"error":str(e)})
    else: raise RuntimeError("Accepted invalid input "+name)
with tempfile.TemporaryDirectory(dir=D/"tmp") as tmp:
    root=Path(tmp)
    fixture=D/"datasets/fixtures/synthetic-v1"
    sources={"fixture":(fixture,0)}
    if (D/"tmp/history-sample/meta/info.json").exists():
        sources["sample"]=(D/"tmp/history-sample",2)
    for name,(src,limit) in sources.items():
        convert(src,root/name,limit)
        result[name]=verify(root/name)
    inputs=root/"input"
    inputs.mkdir()
    manifest=read(fixture/"g1.json")
    manifest["episodes"]=manifest["episodes"][:1]
    ep=manifest["episodes"][0]
    data=dict(np.load(fixture/ep["file"],allow_pickle=False))
    zero=np.zeros_like(data["timestamp"])
    def attempt(case,**kwargs):
        np.savez(inputs/ep["file"],**{**data,**kwargs})
        write(inputs/"g1.json",manifest)
        convert(inputs,root/case)
    t=data["timestamp"]
    attempt("synchronized",clock_state=t,clock_actions=t+.001,clock_head=t+.002)
    assert read(root/"synchronized/quality.json")["episodes"][0]["max_clock_error_s"]["head"]<.003
    result["independent_clock_check"]="PASS"
    for case,changes in [
        ("nonmonotonic",{"timestamp":zero}),
        ("misaligned",{"actions":data["actions"][:-1]}),
        ("nan",{"state":data["state"]*np.nan}),
        ("width",{"actions":np.zeros((64,33))}),
        ("image_count",{"head":data["head"][:-1]}),
        ("video_drift",{"clock_head":t+.03}),
        ("state_clock",{"clock_state":zero}),
        ("unnamed_clock",{"clock_undefined":t}),
    ]: reject(case,lambda:attempt(case,**changes))
    ep["success"]="false"
    reject("invalid_label",lambda:attempt("invalid_label"))
    ep["success"]=True
    manifest["action_names"][:4]=["pose.qx","pose.qy","pose.qz","pose.qw"]
    reject("quaternion",lambda:attempt("quaternion",actions=np.zeros_like(data["actions"])))
result["status"]="PASS"
write(P/"reports/quality-tests.json",result)
print("PASS",len(result["rejected"]))
