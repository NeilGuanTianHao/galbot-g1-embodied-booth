"""SDK 1.10.0 objects and a fake feedback plant. No GalbotRobot instance."""
import time
import unittest
from types import SimpleNamespace

from galbot_sdk.g1 import ControlStatus
import numpy as np
from training.g1_control import Controller, GalbotPort, Limits, JOINTS, Interlock


class Plant:
    def __init__(self):
        self.q=np.asarray([0.]*7+[.08])
        self.n=0
        self.stopped=0
        self.stamp=1_000_000_000
        self.writes=[]
        self.enabled=True
        self.status=ControlStatus.SUCCESS
    def get_device_information(self):
        return {"model":"G1"}
    def get_joint_names(self,active,groups):
        return JOINTS[:7] if groups==["left_arm"] else JOINTS[7:]
    def get_joint_states(self,groups,names):
        return [SimpleNamespace(joint_name=k,timestamp_ns=self.stamp,position=x)
                for k,x in zip(JOINTS,self.q,strict=True)]
    def set_joint_commands(self,items,joint_names,time_from_start_s):
        assert tuple(joint_names)==JOINTS and time_from_start_s==0 and len(items)==8
        self.writes.append([v.position for v in items])
        self.q=np.asarray(self.writes[-1])
        return self.status
    def read(self,end):
        self.n+=1
        self.stamp+=40_000_000
        return dict(device="G1",frame=self.n,arrival=time.monotonic()-.05,
                    clock=dict.fromkeys(("base","left","right"),self.stamp),joint_ns=self.stamp,
                    state=self.q.tolist(),pose=dict(zip(JOINTS,self.q))),None
    def stop(self):
        self.stopped+=1
        return True


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.plant=Plant()
        self.limits=Limits(.6,.6,.3,.03,.01,.01,1,((0,0),(50,.045),(100,.1)))
        self.port=GalbotPort(self.plant,self.limits,lambda t,q:self.plant.enabled,self.plant.stop)
        geometry=SimpleNamespace(speed=dict.fromkeys(JOINTS[:7],1.5),
            check=lambda p,t:dict(angles=0,speed=0,contacts=[]))
        self.clock=[time.monotonic()]
        self.ctl=Controller(geometry,self.limits,lambda:self.clock[0])
        self.seen=[]
        self.pred=np.tile([.15]*7+[25.],(50,1))

    def loop(self,mutate=lambda f:None,n=3,cancelled=lambda:False):
        def read(end):
            f,_=self.plant.read(end)
            self.clock[0]+=.04
            f["arrival"]=self.clock[0]-.015
            mutate(f)
            return f,None
        def predict(f,_):
            self.seen.append(f["state"])
            return self.pred
        self.ctl.run(read,predict,self.port,cycles=n,duration_s=2,cancelled=cancelled,log=lambda *a:None)

    def test_feedback(self):
        self.loop(n=10)
        self.assertEqual(len(self.plant.writes),10)
        np.testing.assert_allclose(self.plant.writes[:-1],self.seen[1:])
        self.assertAlmostEqual(self.plant.q[0],.1)
        self.assertAlmostEqual(self.plant.q[7],.08-.01/3)
        self.assertAlmostEqual(self.limits.width(50),.045)
        self.assertEqual(self.plant.stopped,1)
        with self.assertRaises(Interlock):self.loop()

    def reject(self,mutate=lambda f:None,writes=0):
        with self.assertRaises(Interlock):self.loop(mutate)
        self.assertEqual(len(self.plant.writes),writes)
        self.assertEqual(self.plant.stopped,1)
    def test_expired(self):
        self.reject(lambda f:f.update(arrival=f["arrival"]-1))
    def test_frozen_frame(self):
        self.reject(lambda f:f.update(frame=1),1)
    def test_pre_ack_frame(self):
        def delayed(f):
            if f["frame"]==2:
                f["arrival"]-=.03
        self.reject(delayed,1)
    def test_infer_timeout(self):
        self.reject(lambda f:self.clock.__setitem__(0,self.clock[0]+.7))
    def test_camera_skew(self):
        self.reject(lambda f:f["clock"].update(left=f["joint_ns"]-21_000_000))
    def test_invalid_output(self):
        self.pred[49,2]=float("nan")
        self.reject()
    def test_grip_outside(self):
        self.pred[0,7]=-.01
        self.reject()
    def test_permit_revoked(self):
        self.reject(lambda f:setattr(self.plant,"enabled",f["frame"]==1),1)
    def test_no_retry(self):
        self.plant.status=ControlStatus.COMM_DISCONNECTED
        self.reject(writes=1)
    def test_cancelled(self):
        with self.assertRaises(Interlock):self.loop(cancelled=lambda:True)
        self.assertFalse(self.plant.writes)
        self.assertEqual(self.plant.stopped,1)
    def test_feedback_divergence(self):
        def disturb(f):
            if f["frame"]==2:
                f["pose"][JOINTS[0]]=f["state"][0]=1.
        self.reject(disturb,1)
    def test_missing_stop_ack(self):
        self.port.stop_and_confirm=lambda:False
        with self.assertRaisesRegex(Interlock,"Stop unconfirmed"):self.loop(n=1)
    def test_bad_joint_order(self):
        self.plant.get_joint_names=lambda active,groups:["wrong"]
        with self.assertRaises(Interlock):
            GalbotPort(self.plant,self.limits,lambda *a:True,self.plant.stop)


if __name__=="__main__":
    unittest.main()
