"""Only run on an isolated scratch database."""
import os
import pytest
from backend import core
if "isolated" not in core.D.parts:pytest.skip("require isolated LAB_DATA",allow_module_level=True)
from backend import api,eval_worker
from fastapi.testclient import TestClient

def test_api(monkeypatch):
    base="/api/v1/models/evaluation"
    j="offlinetest"
    i=j+"-33"
    p=core.EX/j/"checkpoints"/"33"
    (p/"params").mkdir(parents=True)
    (p/"_CHECKPOINT_METADATA").touch()
    core.write(core.EX/j/"config.json",dict(dataset="unit"))
    with core.db(True) as c:
        core.put(c,"models",dict(id=i,step=33,job=j,dataset="unit",path=str(p)))
        core.put(c,"jobs",dict(id=j,config={"name":"test"},status="completed"))
    client=TestClient(api.app,headers={"X-PI05":"1"})
    def post(path,**fields):return client.post(base+path,json=fields)
    def stats(verified=False):
        return client.get(base+"/compare",params=dict(ids=i,verified=verified)).json()["models"][0]["closed"]
    assert stats()["physical"]["overall"]["status"]=="NOT_EVALUATED"
    record=dict(trial_id="A",model=i,environment="simulation",protocol="protocol1",timestamp="2026-01-15T10:11:12+08:00",outcome="lift",source="test-only")
    assert post("/trials",**record).status_code==200
    assert post("/trials",**record).status_code==422
    assert post("/trials",**dict(record,environment="physical",outcome="success")).status_code==200
    assert stats()["simulation"]["lift"]["conditional"]["rate"]==0
    assert stats()["physical"]["overall"]["success"]==1
    assert stats(True)["physical"]["overall"]["total"]==0
    assert post("/trials/physical:A/review").status_code==200
    assert stats(True)["physical"]["overall"]["total"]==1
    assert post("/trials",**dict(record,outcome="fake")).status_code==422
    assert post("/trials",**dict(record,trial_id="B",protocol="other")).status_code==200
    assert client.get(base+"/compare",params=dict(ids=i,protocol="protocol1")).json()["models"][0]["closed"]["simulation"]["overall"]["total"]==1
    r=post("/runs",models=[i]).json()[0]
    assert post("/runs",models=[i]).status_code==422
    with core.db(True) as c:core.put(c,"tasks",dict(id="t",kind="train",status="running"))
    monkeypatch.setattr(eval_worker,"available",lambda:pytest.fail("training was not respected"))
    eval_worker.tick()
    assert client.get(base+"/runs").json()[0]["status"]=="queued"
    assert post("/runs/"+r["id"]+"/cancel").json()["status"]=="cancelled"
    with core.db(True) as c:
        core.put(c,"assessments",dict(r,status="running"))
        with pytest.raises(ValueError):core.queue(c,"train","new")
    assert post("/runs/"+r["id"]+"/cancel").json()["status"]=="cancelling"

