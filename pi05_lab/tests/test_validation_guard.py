import json
import pytest
from training.validation_guard import Guard, save_reasons, checkpoint_budget


def cfg(**kwargs):
    return dict(dict(validation=2,steps=20,save=6,save_best=True,early_stopping=True),**kwargs)


def test_decisions():
    c=cfg()
    g=Guard(c)
    for i in range(1,9):
        d=g.observe(i,1/i,i/100 if i%2==0 else None)
        if i%2:
            assert d is None
            continue
        assert d["stale"]==i//2-1
        assert (d["warning"]=="overfit")==(i>=6)
        assert d["early_stop"]==(i==8)
        assert save_reasons(c,i,20,d,False)=={2:["best"],4:[],6:["periodic"],8:["early_stop"]}[i]


def test_delta_plateau_reset_and_ties():
    g=Guard(cfg(min_delta=.05))
    assert g.observe(2,1,.5)["improved"]
    d=g.observe(4,1,.49)
    assert d["improved"] and d["stale"]==1
    d=g.observe(6,1,.49)
    assert not d["improved"] and d["warning"]=="plateau" and d["best_step"]==4
    d=g.observe(8,1,.43)
    assert d["stale"]==0 and not d["warning"]
    for x in (float("inf"),float("nan")):
        with pytest.raises(ValueError):g.observe(10,1,x)
    assert g.last["best_step"]==8


def test_no_duplicate_or_spurious_stop():
    c=cfg(steps=6,patience=1)
    g=Guard(c)
    assert save_reasons(c,6,6,g.observe(6,1,.1),False)==["best","periodic","final"]
    assert save_reasons(c,1,6,None,True)==["manual"]
    for opts in (dict(steps=4),dict(early_stopping=False)):
        g=Guard(cfg(patience=1,**opts))
        g.observe(2,1,.1)
        assert not g.observe(4,.8,.2)["early_stop"]
    assert save_reasons(dict(save=5),3,10,dict(improved=True,early_stop=False),False)==[]


@pytest.mark.parametrize("best",[True,False])
def test_budget(best):
    for a in range(1,14):
        for b in range(1,16):
            for start in (0,3,14,19):
                c=cfg(save=a,validation=b,save_best=best,resume={"step":start})
                assert checkpoint_budget(c)==sum(i==20 or i%a==0 or (best and i%b==0) for i in range(start+1,21))


def test_collect(tmp_path,monkeypatch):
    from backend import core
    monkeypatch.setattr(core,"EX",tmp_path)
    monkeypatch.setattr(core,"DB",tmp_path/"test.sqlite")
    core.init()
    p=tmp_path/"unit"
    p.mkdir()
    c=cfg(mode="full",dataset="sample",fixture=True)
    j=dict(id="unit",config=c,status="running")
    g=Guard(c)
    with core.db(True) as db:
        for i in [2,4,6]:
            core.write(p/"validation-progress.json",dict(step=i,count=1,total=2,mean=.1))
            core.collect(db,j)
            assert j["validating"]["step"]==i
            val={2:.2,4:.1,6:.3}[i]
            d=g.observe(i,1/i,val)
            with (p/"metrics.jsonl").open("a") as f:
                print(json.dumps(dict(step=i,loss=1/i,validation_loss=val,guard=d)),file=f)
            core.collect(db,j)
            assert "validating" not in j and j["guard"]["step"]==i
            if i==4:assert j["best"]["step"]==2
            v=dict(step=i,time=i,path=str(p/str(i)),validation_loss=val)
            core.write(p/f"saved-{i}.json",v)
            if d["improved"]:core.write(p/"best.json",v)
            core.collect(db,j)
            if i==2:core.put(db,"models",dict(core.get(db,"models","unit-2"),archived=True))
        for tab in ("models","checkpoints"):
            assert [m["step"] for m in core.rows(db,tab) if m["best"]]==[4]
        assert core.get(db,"models","unit-2")["archived"]
    assert [m["step"] for m in core.chart_metrics("unit",6)]==[2,4,6]


def test_plan(tmp_path,monkeypatch):
    from backend.autoplan import budget_plan
    a=dict(windows={"train":39474},valid_episodes=18,model=dict(warmup=1000))
    for strategy in ("fast","balanced","quality"):
        for mode in ("full","lora"):
            plan=budget_plan(a,strategy,None,2,2,mode,None,620*2**30)
            assert plan["count"]==checkpoint_budget(dict(plan,save_best=True))
            assert plan["reserve_gib"]<620


def test_api_guard(tmp_path,monkeypatch):
    import os
    from backend import core
    # Import API only on a dedicated test database.
    if not os.getenv("LAB_DATA") or "isolated" not in core.DB.parts:
        pytest.skip("requires LAB_DATA pointing at an isolated directory")
    from backend import api
    params=dict(name="test",dataset="unit",mode="lora",fsdp=1,gpus=[0],batch=1,
                lr=.00001,warmup=2,steps=30,validation=2,save=6,seed=42)
    defaults=api.Job(**params).model_dump()
    assert defaults["save_best"] and defaults["early_stopping"]
    for bad in (dict(min_delta=-1),dict(patience=0),dict(warn_patience=-1)):
        with pytest.raises(ValueError): api.Job(**params,**bad)
    for bad in (dict(warn_patience=4),dict(save_best=False)):
        with pytest.raises(ValueError): api.validate_job(None,dict(defaults,**bad))
    monkeypatch.setattr(api,"create_job",lambda c,cfg:cfg)
    with core.db(True) as db:
        core.put(db,"jobs",dict(id="guardresume",config=params))
        core.put(db,"checkpoints",dict(id="guardresume-3"))
    new=api.resume("guardresume",3,80)
    assert new["save_best"] and new["early_stopping"] and new["resume"]["step"]==3
