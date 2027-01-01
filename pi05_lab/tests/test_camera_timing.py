"""Numerical regressions for the preview estimator. No real captures required."""
import numpy as np
from adapters.camera_timing import estimate

def test_estimate():
    gen=np.random.default_rng(12)
    n=620
    speed=np.zeros(n)
    for center,width in [(39,11),(167,29),(286,8),(373,11),(492,20)]:
        speed+=.003*np.exp(-.5*((np.arange(n)-center)/width)**2)
    state=np.zeros((n,16))
    state[:,0]=np.cumsum(speed)
    def signal(delay):
        a=np.arange(n)-delay
        return np.interp(a,np.arange(n),speed,left=0,right=0)+gen.normal(0,.0001,n)
    def views(delay):
        return {"head":signal(delay),"left_hand":signal(2),"right_hand":signal(3)}
    for delay in (-51,0,89):
        result=estimate(state,views(delay),30)
        assert result["apply"]==(delay!=0)
        assert abs(result["lag"]-delay)<=2
        if delay:
            anchors=np.array(result["views"]["head"])
            f=np.arange(n)
            assert np.min(np.diff(f+np.rint(np.interp(f,*anchors.T))))>=0
    assert estimate(np.zeros_like(state),views(40),30) is None
    assert estimate(state[:40],views(40),30) is None
    state[:,7]=state[:,0]
    assert estimate(state,views(45),30) is None

if __name__=="__main__":
    test_estimate()
    print("PASS positive, negative, zero offsets and low-evidence guards")
