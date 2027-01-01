"""GRASP observations for LAB. Uses the local evaluator and never imports the robot SDK."""
import base64
import http.client
import io
import json
import re
import sys
import time

import numpy as np
from PIL import Image
from backend.core import D, PRO, db, need, now, read, write
from backend.g1_models import GRASP_ID, evaluator, selection
from training.g1_control import valid_state
from training.g1_preview import Preview
from training.put_guard import evaluate, sdk_state


def predict(frame,images,prompt):
    payload=dict(prompt=prompt,state=sdk_state(frame["state"]).tolist())
    for view,a in images.items():
        need(a.shape==(224,224,3) and a.dtype==np.uint8 and a.std()>1,"Invalid image")
        buf=io.BytesIO()
        Image.fromarray(a).save(buf,format="PNG",compress_level=1)
        payload[view]=base64.b64encode(buf.getvalue()).decode("ascii")
    evaluator(prompt)
    conn=http.client.HTTPConnection("127.0.0.1",8099,timeout=1)
    try:
        conn.request("POST","/infer",json.dumps(payload,allow_nan=False),{"Content-Type":"application/json"})
        resp=conn.getresponse()
        need(resp.status==200,"Inference failed")
        d=json.loads(resp.read(100000))
    finally:
        conn.close()
    need(d["ok"] is True and d["prompt"]==prompt,"Prompt mismatch")
    pred=np.asarray(d["actions"],dtype=float)
    need(pred.shape==(50,8) and np.isfinite(pred).all(),"Invalid GRASP output")
    return pred,d["inference_ms"]


def run(i):
    need(re.fullmatch("[0-9a-f]{32}",i),"Invalid session")
    p=D/"runtime"/i
    spec=read(p/"spec.json")
    with db() as c:
        item=selection(c,GRASP_ID,spec["target"])
    need(spec["readonly"] is True and all(spec[k]==v for k,v in item.items()),"Shadow only")
    prompt=item["prompt"]
    root=PRO/item["dataset"]
    norm=read(root/"assets/g1/norm_stats.json")["norm_stats"]["state"]
    poses=[]
    for idx,row in enumerate(read(root/"quality.json")["episodes"]):
        if row["split"]=="train" and row["task"]==prompt:
            with np.load(root/f"ep{idx}.npz",allow_pickle=False) as z:
                poses.append(z["state"][0,:7])
    need(len(poses)>2,"No matching GRASP training split")
    poses=np.array(poses)
    dist=abs(poses[:,None]-poses[None]).max(axis=2)
    np.fill_diagonal(dist,np.inf)
    reference=(poses,float(np.percentile(dist.min(axis=1),95)))
    preview=Preview()
    write(p/"ready.json",dict(time=now(),device=evaluator(prompt),prompt=prompt))
    prev=0
    start=time.monotonic()
    while not (p/"stop").exists():
        need(time.monotonic()-start<220,"Observation timeout")
        if not (p/"input.npz").exists() or read(p/"frame.json",{}).get("frame",0)<=prev:
            time.sleep(.015)
            continue
        with np.load(p/"input.npz",allow_pickle=False) as z:
            f=json.loads(str(z["meta"]))
            images={k:z[k] for k in ("base","left","right")}
        valid_state(f)
        need(f["frame"]>prev,"Duplicate observation")
        prev=f["frame"]
        if not 0<=time.monotonic()-f["arrival"]<.65:continue
        a,ms=predict(f,images,prompt)
        q=sdk_state(f["state"])
        record=dict(frame=prev,clock=str(f["clock"]["base"]),state=q.tolist(),action=a.tolist(),
                    inference_ms=ms,first_rad=float(abs(a[0,:7]-q[:7]).max()),
                    grip_out=int(((a[:,7]<0)|(a[:,7]>100)).sum()),sim=preview.check(f["pose"],a),
                    ood=np.flatnonzero((q<norm["q01"])|(q>norm["q99"])).tolist(),execution=False)
        record["guard"]=evaluate(preview,reference,f,record)
        age=(time.monotonic()-f["arrival"])*1000
        if not 0<=age<650 or (p/"stop").exists():continue
        record.update(age_ms=round(age,2),time=now())
        with (p/"predictions.jsonl").open("a") as out:print(json.dumps(record,allow_nan=False),file=out)
        write(p/"prediction.json",record)


if __name__=="__main__":
    run(sys.argv[1])
