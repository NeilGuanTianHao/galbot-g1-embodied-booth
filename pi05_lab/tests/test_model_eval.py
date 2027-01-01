import unittest
import numpy as np
from backend.assessment import interval,rates,trend
from training.assessment import stats,summarize,columns
class Evaluation(unittest.TestCase):
    def test_wilson_and_empty(self):
        self.assertEqual(interval(0,0)["status"],"NOT_EVALUATED")
        self.assertAlmostEqual(interval(5,10)["ci"][0],.23659,places=4)
        self.assertIsNone(rates([])["lift"]["conditional"]["ci"])
    def test_stages(self):
        a=rates([{"outcome":s} for s in ("reach","grasp","lift","finish","success")])
        self.assertEqual(a["lift"]["all"]["rate"],.4)
        self.assertEqual(a["lift"]["conditional"]["rate"],2/3)
        self.assertEqual(a["overall"]["failure"],4)
        self.assertIsNone(rates([{"outcome":"reach"}])["grasp"]["conditional"]["rate"])
    def test_gap(self):
        p=trend([dict(step=i,validation_loss=v,train_eval_loss=t,loss=77) for i,(v,t) in enumerate([(3,None),(2,2),(3,1),(4,0)])])
        self.assertIsNone(p[0]["gap"])
        self.assertTrue(p[1]["best"] and p[3]["overfit"] and p[3]["rising"])
        self.assertEqual(p[3]["gap"],4)
    def test_units(self):
        c=columns(dict(action_names=["left_arm_joint1","right_arm_joint1","gripper","base_x","base_yaw"],action_units=["rad","rad","raw","m","rad"]),5)
        y=np.zeros((2,50,5))
        x=y+[1,2,90,3,1]
        a=summarize(dict(normal=x,mask_base=2*x),y,c)
        self.assertEqual(len(a),5)
        self.assertEqual(a["gripper / raw"]["steps"][0]["mae"],90)
        self.assertEqual(a["right_arm / rad"]["ablation"]["mask_base"]["delta_mae"],2)
        self.assertAlmostEqual(stats(np.arange(101))["p95"],95)
        with self.assertRaises(ValueError):summarize(dict(normal=x*np.nan),y,c)
    def test_training_metric_active_axes(self):
        from training.validation_metrics import normalized_mae
        from types import SimpleNamespace
        data=SimpleNamespace(axes={"actions":[0,2]},meta={"action_dim":3})
        y=np.zeros((2,50,32))
        x=y.copy()
        x[:,:,:]=500
        x[:,:,0]=.2
        x[:,:,2]=.6
        np.testing.assert_allclose(normalized_mae(data,x,y),[.4,.4])
        data.axes=None
        x[:,:,1]=.1
        np.testing.assert_allclose(normalized_mae(data,x,y),[.3,.3])

    def test_grasp_summary(self):
        from training.grasp_v2 import summarize as sweep
        result=sweep([dict(split=s,anchor="start",validation_loss=.01,axis_mae=[.1]*7+[90],mae=.25)
                      for s in ["validation","train"] for _ in range(72)])
        self.assertAlmostEqual(result["action_mae"],.25)
        self.assertAlmostEqual(result["validation_arm_mae_rad"],.1)
        self.assertAlmostEqual(result["validation_gripper_mae"],90)

if __name__=="__main__":unittest.main()

