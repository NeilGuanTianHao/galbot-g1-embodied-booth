"""Integration test only. Real GRASP inference with frozen RGB and synthetic position feedback.

No hardware SDK client or observer lease. Every packet goes only to Plant.
"""
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from backend.core import D,read
from test_g1_control import Plant
from training.g1_control import Limits,check
from training.grasp_loop import BlueCow,run_supervised
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from grasp_live_loop import LocalEval


class FixturePolicy(BlueCow):
    def __init__(self):
        self.server=LocalEval()
        self.geometry=self.server.geometry

    def __call__(self,frame,images):
        return self.server(frame,images)


class FixtureSite:
    def __init__(self,frame,images):
        self.robot=Plant()
        self.robot.q=np.array(frame["state"])
        self.base=frame
        self.images=images
        self.rows=[]
        self.limits=Limits(.65,.65,.3,.03,.01,.01,1,((0,0.),(100,.1)))

    def approved(self,job,step,prompt):
        return type(self.robot) is Plant and step==59211 and prompt=="Grasp the blue cow with the left hand."

    @contextlib.contextmanager
    def exclusive_session(self):
        yield self

    def receive(self,end):
        time.sleep(.035)
        f,_=self.robot.read(end)
        f["pose"]=dict(self.base["pose"],**f["pose"])
        f["arrival"]=time.monotonic()
        return f,self.images

    def cancelled(self):
        return False

    def permit(self,t,q):
        return type(self.robot) is Plant and tuple(self.robot.q)==q

    def stop_and_confirm(self):
        return self.robot.stop()

    def record(self,target,actions,sent):
        if self.rows:
            np.testing.assert_allclose(target.measured,self.robot.writes[-2],atol=1e-7,rtol=0)
        self.rows.append(target)


if __name__=="__main__":
    import re
    check(re.fullmatch("[a-f0-9]{32}",sys.argv[1]),"Snapshot ID")
    folder=D/"runtime"/sys.argv[1]
    check(read(folder/"closed.json")["code"]==0 and read(folder/"spec.json")["readonly"] is True,
          "A closed read-only snapshot is required")
    with np.load(folder/"input.npz",allow_pickle=False) as z:
        site=FixtureSite(json.loads(str(z["meta"])),{k:z[k].copy() for k in ("base","left","right")})
    policy=FixturePolicy()
    try:
        run_supervised(policy,site,cycles=20,duration_s=10)
    finally:
        print(json.dumps(dict(fixture=True,live_motion=False,cycles=len(site.rows),writes=len(site.robot.writes),
                              feedback_pairs=max(0,len(site.rows)-1),stops=site.robot.stopped)))
    check(len(site.rows)==len(site.robot.writes)==20 and site.robot.stopped==1,"Incomplete simulated loop")
