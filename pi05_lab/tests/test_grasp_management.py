import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from training import rolling as r
from training.validation_guard import Guard,checkpoint_budget
from backend import train_watch as tw


def config():
    return dict(r.BASELINE,contract=dict(axes={"state":list(range(8)),"actions":list(range(8))}))


def test_threshold():
    g=Guard(config())
    for i in (250,500,750):
        d=g.observe(i,1,.01)
        assert not d['monitoring'] and d["stale"]==0
    d=g.observe(1000,1,.1)
    assert d["reference"]==.1 and d["best_loss"]==.01
    assert g.observe(1250,1,.0996)["stale"]==1
    assert g.observe(1500,1,.0995)["stale"]==0
    for n in range(1,6):
        d=g.observe(1500+n*250,1,.0994)
        assert d["early_stop"]==(n==5) and d["stale"]==n


def test_best_rank_independent():
    g=Guard(config())
    items=[]
    for step,value in [(1000,.1),(1250,.09999),(1500,.09998),(1750,.099985)]:
        d=g.observe(step,1,value)
        reasons=r.reasons_for(items,step,d)
        if reasons:items.append(dict(step=step,validation_loss=value,reasons=reasons))
    assert d["stale"]==3 and d["best_step"]==1500
    assert [x["step"] for x in r.ranked(items)]==[1500,1750]
    assert r.keep_set(items)=={1000,1500,1750}
    assert len(r.reasons_for([],500,dict(loss=.1)))==2
    assert checkpoint_budget(config())==5
    with pytest.raises(ValueError):checkpoint_budget(dict(config(),gradient_checkpointing=False))


def test_disk(tmp_path,monkeypatch):
    g=r.GIB
    assert r.disk_state(149*g,60*g)['warning']
    assert r.disk_state(159*g,60*g)['blocked']
    assert not r.disk_state(160*g,60*g)['blocked']
    k=r.Rolling.__new__(r.Rolling)
    k.folder=k.target=tmp_path
    k.stopping=lambda:False
    k.estimate=75*g
    free=iter([170*g,180*g])
    monkeypatch.setattr(r.shutil,"disk_usage",lambda _:SimpleNamespace(free=next(free)))
    states=[]
    monkeypatch.setattr(r.time,"sleep",lambda _:states.append(r.read(tmp_path/'disk.json')))
    assert k.inspect(writing=True) and states[0]['paused'] and not r.read(tmp_path/'disk.json')['paused']


@pytest.mark.parametrize("msg,tag",[("CUDA out of memory","GPU OOM"),("NCCL error","FSDP"),("CUDA_ERROR","GPU fault"),("Non-finite gradients","nonfinite"),("Orbax save failure","checkpoint")])
def test_failure(msg,tag,tmp_path):
    log=tmp_path/"train.log"
    log.write_text(msg)
    assert tag in tw.failure_reason(log,1)


def test_watch(tmp_path,monkeypatch):
    (tmp_path/"checkpoints").mkdir()
    watch=tw.Watch(tmp_path,[dict(uuid=x,index=i) for i,x in enumerate(["a","b"])])
    monkeypatch.setattr(tw.subprocess,"check_output",lambda *a,**kw:"0, a, 40, 0\n1, b, 40, 0\n")
    watch.tick()
    watch.next=0
    watch.since-=1900
    with pytest.raises(RuntimeError,match="watchdog"):watch.tick()
    watch.next=0
    monkeypatch.setattr(tw.subprocess,"check_output",lambda *a,**kw:"0, a, 40, 0\n")
    with pytest.raises(RuntimeError,match="GPU disappeared"):watch.tick()
