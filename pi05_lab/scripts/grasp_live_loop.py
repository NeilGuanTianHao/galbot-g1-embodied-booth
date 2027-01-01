"""Live shadow test only. No actuator handle, no robot control endpoints."""
import fcntl
import base64
import io
import http.client
import json
import os
from pathlib import Path
import signal
import statistics
import time

import numpy as np
import psutil
from backend.core import D, EX, db, gpu, read, shadow_busy, uid, write
from g1_observe import ROOT, lease, free
from training.g1_control import Controller, Limits, PROMPT, check, valid_state, Interlock
from training.grasp_loop import BlueCow, JOB, STEP
from training.put_guard import sdk_state
from training.g1_preview import Preview


class LocalEval:
    """Only for observation. The existing local evaluation service owns its GPU and seed."""
    @staticmethod
    def request(path,payload=None):
        conn=http.client.HTTPConnection("127.0.0.1",8099,timeout=.6)
        try:
            if payload is None:
                conn.request("GET",path)
            else:
                conn.request("POST",path,json.dumps(payload,allow_nan=False),{"Content-Type":"application/json"})
            response=conn.getresponse()
            check(response.status==200,"Local evaluation unavailable")
            data=json.loads(response.read(100000))
            check(data["ok"] is True,"Inference failed")
            return data
        finally:
            conn.close()

    def __init__(self):
        self.verify()
        self.geometry=Preview()

    def verify(self):
        d=self.request("/health")
        check(d["job"]==JOB and d["step"]==STEP and PROMPT in d["prompts"] and
              Path(d["checkpoint"]).resolve()==(EX/JOB/"checkpoints"/str(STEP)).resolve(),
              "Wrong evaluation model")
        self.device=d["device"]

    def __call__(self,frame,images):
        from PIL import Image
        self.verify()
        payload=dict(prompt=PROMPT,state=sdk_state(frame["state"]).tolist())
        for k in ("base","left","right"):
            a=images[k]
            check(a.shape==(224,224,3) and a.dtype==np.uint8 and a.std()>1,"Invalid image")
            buf=io.BytesIO()
            Image.fromarray(a).save(buf,format="PNG",compress_level=1)
            payload[k]=base64.b64encode(buf.getvalue()).decode("ascii")
        d=self.request("/infer",payload)
        check(d.get("prompt")==PROMPT,"Prompt mismatch")
        self.ms=d["inference_ms"]
        return np.asarray(d["actions"],dtype=float)


class Recorder:
    """Construct and check real SDK objects without acquiring a robot handle."""
    def __init__(self):
        from galbot_sdk.g1 import JointCommand
        self.command_type=JointCommand
        self.count=0
        self.stopped=False

    def submit(self,target,packet,deadline):
        check(not self.stopped and time.monotonic()<deadline,"Expired preview")
        check(len(packet)==8 and abs(packet[7].position-target.positions[7])<1e-7,"SDK round trip")
        self.count+=1

    def stop(self):
        self.stopped=True


def resources(local):
    if not local:
        check(os.environ["CUDA_VISIBLE_DEVICES"]=="1","Wrong device")
        card=next(x for x in gpu() if x["index"]==1)
        check(card["free"]>32000 and card["util"]<15 and psutil.virtual_memory().available>28*2**30,
              "Insufficient GPU or RAM")
        for proc in card["processes"]:
            cmd=Path(f"/proc/{proc['pid']}/cmdline").read_bytes()
            check(b"/opt/qwen3-tts-local/" in cmd and b"18103" in cmd,"GPU occupied")
    with db() as conn:
        check(not shadow_busy(conn) and not conn.execute(
            "SELECT 1 FROM tasks WHERE json_extract(doc,'$.kind') IN ('train','autoconfig') "
            "AND json_extract(doc,'$.status') IN ('running','queued') LIMIT 1").fetchone(),"LAB busy")
    free()
    b=read(ROOT/"bridge.json")
    check(not lease() and not b["busy"] and 0<=time.time()-b["time"]<3,"Observer busy")


def run():
    local=os.environ.get("G1_EVAL_LOCAL")=="1"
    resources(local)
    p=ROOT/uid()
    p.mkdir(mode=0o700)
    print(p,flush=True)
    write(p/"spec.json",dict(job=JOB,step=STEP,skill="GRASP",toy="blue cow",prompt=PROMPT,
                             source="live_shadow_loop",readonly=True,control=False,
                             inference="localhost:8099" if local else "embedded",seed=None if local else 173))
    policy=LocalEval() if local else BlueCow()
    recorder=Recorder()
    # Test envelope only. These values are never passed to the physical host.
    limits=Limits(.65,.65,.3,.03,.01,.01,1,((0,0.),(100,.1)))
    ctl=Controller(policy.geometry,limits)
    print("Warmed",policy.device,flush=True)
    free()
    check(not lease(),"Another observation active")
    rows=[]
    attempts=[]
    diagnostics=os.environ.get("G1_OBSERVE_AFTER_REJECTION")=="1"
    stop=p/"stop"
    def interrupted(*unused):
        stop.touch()
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGINT,interrupted)
    def receive(end):
        while time.monotonic()<end and not stop.exists():
            check(lease() in (None,p.name),"Observer changed")
            check(not (p/"failure.json").exists() and not (p/"closed.json").exists(),"Observer unavailable")
            if ctl.sent is not None and not recorder.stopped:
                check(time.monotonic()-ctl.sent<limits.gap_s,"Observation timeout")
            write(ROOT/"lease.json",dict(id=p.name,time=time.time()))
            if (p/"input.npz").exists():
                with np.load(p/"input.npz",allow_pickle=False) as data:
                    meta=json.loads(str(data["meta"]))
                    if not attempts or meta["frame"]>attempts[-1]["frame"]:
                        return meta,{k:data[k].copy() for k in ("base","left","right")}
            time.sleep(.008)
        raise TimeoutError("No synchronized observation")

    def log(target,actions,sent):
        r=dict(frame=target.frame,clock=str(target.clock_ns),joint_ns=str(target.joint_ns),
               age_ms=(sent-target.arrival)*1000,ms=policy.ms,finished=sent,raw_peak=target.raw_peak,
               peak=float(max(abs(a-b) for a,b in zip(target.measured[:7],target.positions[:7]))*30),
               first_width=float(actions[0,7]),grip_out=int(((actions[:,7]<0)|(actions[:,7]>100)).sum()),
               sdk_width_m=target.positions[7],execution=False)
        with (p/"cycles.jsonl").open("a") as f:print(json.dumps(r,allow_nan=False),file=f)
        rows.append(r)
        if len(rows)%10==0:print("cycles",len(rows),flush=True)
    def infer(frame,images):
        valid_state(frame)
        a=policy(frame,images)
        check(a.shape==(50,8) and np.isfinite(a).all(),"Invalid prediction")
        entry=dict(frame=frame["frame"],clock=str(frame["clock"]["base"]),joint_ns=str(frame["joint_ns"]),
                   ms=policy.ms,at=time.monotonic(),age_ms=(time.monotonic()-frame["arrival"])*1000,
                   first_grip=float(a[0,7]),first_speed=float(max(abs(a[0,:7]-frame["state"][:7]))*30),
                   port_stopped=recorder.stopped,execution=False)
        attempts.append(entry)
        with (p/"observations.jsonl").open("a") as f:print(json.dumps(entry,allow_nan=False),file=f)
        return a
    reject=None
    try:
        try:
            ctl.run(receive,infer,recorder,cycles=60,duration_s=40,cancelled=stop.exists,log=log)
        except Interlock as exc:
            reject=str(exc)
            write(p/"rejected.json",dict(reason=reject,count=len(rows),last=attempts[-1] if attempts else None))
            if not (diagnostics and recorder.stopped and reject=="Raw gripper target outside [0,100]"):
                raise
            # The output path stays latched off. Continue collecting model statistics only.
            end=time.monotonic()+15
            while len(attempts)<60:
                f,x=receive(end)
                infer(f,x)
    finally:
        stop.touch()
        for _ in range(110):
            if (p/"closed.json").exists():break
            time.sleep(.1)
        closed=read(p/"closed.json",{})
        write(p/"finish.json",dict(count=len(rows),closed=closed,stopped=recorder.stopped,execution=False))
    check(closed.get("code")==0 and recorder.count==len(rows) and len(attempts)==60 and
          recorder.stopped and (reject or len(rows)==60),"Incomplete session")
    summary=dict(session=p.name,device=policy.device,count=len(rows),execution=False,
                 observations=len(attempts),rejected=reject,full_loop_pass=reject is None,
                 inference_hz=(len(attempts)-1)/(attempts[-1]["at"]-attempts[0]["at"]),
                 median_ms=statistics.median(r["ms"] for r in attempts),
                 p95_age_ms=float(np.percentile([r["age_ms"] for r in attempts],95)),
                 peak=max((r["peak"] for r in rows),default=None),raw_peak=max(r["first_speed"] for r in attempts),
                 bad_grip=sum(not 0<=r["first_grip"]<=100 for r in attempts))
    write(p/"summary.json",summary)
    print(json.dumps(summary),flush=True)
    check(reject is None,"Interlock fired. Only diagnostic data collected afterwards.")


if __name__=="__main__":
    with (D/"logs/put-shadow.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
