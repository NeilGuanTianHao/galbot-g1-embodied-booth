"""Full-only admission and evidence gates, using in-memory substitutions."""
from pathlib import Path
import pytest
from backend import worker
import runpy
check=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/full_evidence.py'))['check']

def test_missing_qualification_mount(monkeypatch):
    monkeypatch.setattr(worker.os.path,'ismount',lambda x:False)
    monkeypatch.setattr(worker.psutil,'virtual_memory',lambda:type("VM",(),{"available":60*2**30}))
    with pytest.raises(ValueError,match="验收盘"):
        worker.capacity(dict(mode="full",gpus=[0],steps=2,save=2,fixture=True,
            qualification_dir="/data2/pi05-g1/full-tests/dummy"),
            cards=[dict(index=0,processes=[],util=0,free=72816,uuid="test")])

def test_reject_mismatched_path(monkeypatch):
    monkeypatch.setattr(worker.psutil,'virtual_memory',lambda:type("VM",(),{"available":60*2**30}))
    with pytest.raises(ValueError,match="验收盘"):
        worker.capacity(dict(mode="full",gpus=[0],steps=2,save=2,fixture=True,
            qualification_dir="/data/pi05-g1/datasets/raw"),
            cards=[dict(index=0,processes=[],util=0,free=72816,uuid="test")])

def test_lora_cannot_qualify_full(tmp_path,monkeypatch):
    # Historical smoke jobs are retired. Never depend on the live LAB database.
    from backend import core
    monkeypatch.setattr(core,"DB",tmp_path/"test.sqlite")
    monkeypatch.setitem(check.__globals__,"EX",tmp_path)
    core.init()
    cfg=dict(fsdp=2,mode="lora",fixture=True,dataset="fixture1",batch=2,gpus=[0,1])
    with core.db(True) as c:
        core.put(c,"jobs",dict(id="dual01",status="completed",config=cfg))
        core.put(c,"checkpoints",dict(id="dual01-2"))
    d=tmp_path/"dual01"
    d.mkdir()
    core.write(d/"config.json",cfg)
    (d/"train.log").touch()
    with pytest.raises(ValueError,match='unexpected mode'):
        check('dual01','dual02')
