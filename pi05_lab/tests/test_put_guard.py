"""Offline guard invariants. Run with the train interpreter and JAX_PLATFORMS=cpu."""
import unittest
import numpy as np
from training.g1_preview import ARM
from training.put_guard import evaluate, sdk_state


class FakeGeometry:
    speed = dict.fromkeys(ARM,1.5)
    def check(self,pose,path):
        return dict(links=[],speed=0,angles=0,contacts=[])


class Guard(unittest.TestCase):
    def setUp(self):
        self.obs=dict(frame=1,device="G1",clock={"base":10},state=[0.]*7+[.05],
                      pose=dict.fromkeys(ARM,0.),skew=1.,joint_skew=1.)
        self.pred=dict(frame=1,clock="10",state=[0.]*7+[50.],action=[[.4]*7+[-2.] for _ in range(50)],
                       sim=dict(speed=1,angles=0,contacts=[]))

    def evaluate(self):
        return evaluate(FakeGeometry(),(np.zeros((50,7)),.2),self.obs,self.pred)

    def test_raw_preserved(self):
        self.pred["action"][-1][-1]=101.
        g=self.evaluate()
        self.assertIs(g["execution_allowed"],False)
        self.assertEqual(self.pred["action"][0][-1],-2.)
        self.assertEqual(g["clipped"],50)
        self.assertEqual(g["values"][0][-1],0)
        self.assertEqual(g["values"][-1][-1],100)
        path=np.array(g["values"])[:,:7]
        self.assertLessEqual(abs(np.diff(path,axis=0,prepend=np.zeros((1,7)))).max()*30,1.350001)
        self.assertEqual(g["end_error"],0)

    def test_units(self):
        self.assertEqual(sdk_state(self.obs["state"])[7],50.)
        self.assertEqual(self.obs["state"][7],.05)
        for x in [50.,np.nan,np.inf,-.001,.121]:
            with self.assertRaises(ValueError):
                sdk_state([0.]*7+[x])
        self.pred["state"][7]=.05
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_mismatch(self):
        for key,value in [("frame",2),("skew",20.01),("joint_skew",12.01),("device","other")]:
            with self.subTest(key=key):
                prior=self.obs[key]
                self.obs[key]=value
                with self.assertRaises(ValueError):
                    self.evaluate()
                self.obs[key]=prior
        self.pred["action"][1][3]=np.nan
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_no_authority(self):
        self.pred["action"]=[[0.]*7+[50.]]*50
        self.pred["sim"]["speed"]=0
        result=self.evaluate()
        self.assertIs(result["execution_allowed"],False)
        self.assertIn("read_only",result["flags"])
        self.assertEqual(result["clipped"],0)


if __name__=="__main__":
    unittest.main()
