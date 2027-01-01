"""Exercise actual worker recovery and ASGI gates against an isolated SQLite database."""
import os, sys, subprocess, time, sqlite3, json, tempfile, pathlib, pytest

def test_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_DATA",str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","")
    args=[sys.executable,"-c"]
    seed="""
from backend.core import *
bootstrap()
with db(True) as c:
    for k in ['queued','starting','running','stopping','draft','completed']:
        collect(c,{"id":k,"config":{},"status":k})
    for status in ['running','queued']:
        put(c,"tasks",dict(id=status,status=status,kind="train",ref=status))
    for t,status in [('uploads','verifying'),('versions','converting'),('exports','queued')]:
        put(c,t,dict(id='example',status=status))
"""
    subprocess.run(args+[seed],check=True)
    proc=subprocess.Popen([sys.executable,"-m","backend.worker"])
    try:
        with sqlite3.connect(tmp_path/"database/lab.sqlite") as db:
            def result(table):
                return dict(db.execute(f"select id,json_extract(doc,'$.status') from {table}"))
            for j in range(100):
                if result("jobs")["running"]=="interrupted": break
                assert proc.poll() is None
                time.sleep(.05)
            assert result("jobs")==result("experiments")=={k:("interrupted" if k not in ("draft","completed") else k) for k in ["running","queued","starting","stopping","draft","completed"]}
            for table in ("tasks","uploads","versions","exports"):
                assert set(result(table).values())=={"interrupted"}
            assert not (tmp_path/"experiments").exists()
    finally:
        proc.terminate()
        proc.wait(timeout=5)

def test_isolation(tmp_path,monkeypatch):
    monkeypatch.setenv("LAB_DATA",str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","")
    program="""
from backend import api, worker
from backend.core import *
from fastapi.testclient import TestClient
client=TestClient(api.app,headers={"X-PI05":"1"})
cards=[dict(index=0,uuid="external-device",processes=[dict(pid=2147483647)],util=0,free=73000)]
api.gpu=worker.gpu=lambda: cards
cfg=dict(name="offline check",dataset="fixture1",mode="lora",gpus=[0],fsdp=1,batch=1,lr=.000025,warmup=1000,steps=5,save=5,validation=5,seed=42)
with db(True) as c:
    put(c,"jobs",dict(id="test",status="draft",config=cfg))
    put(c,"checkpoints",dict(id="test-3",step=3))
for endpoint in ("/jobs","/jobs/test/start","/jobs/test/resume?step=3&steps=5"):
    r=client.post("/api/v1"+endpoint,json=cfg)
    assert r.status_code==422 and "GPU" in r.json()["detail"],r.text
assert client.post("/api/v1/jobs",json=cfg,headers={"Origin":"https://example.org"}).status_code==403
assert client.post("/api/v1/jobs",json=cfg,headers={"X-PI05":"0"}).status_code==403
with db() as c:
    assert rows(c,"tasks")==[] and len(rows(c,"jobs"))==1 and get(c,"jobs","test")["status"]=="draft"
"""
    subprocess.run([sys.executable,"-c",program],check=True)
