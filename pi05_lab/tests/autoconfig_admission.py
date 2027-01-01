
"""Exercise the public job API on copies of archived qualification records, with no worker."""
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient


def exercise(snapshot, report, root):
    os.environ["LAB_DATA"] = str(root)
    database = root / "database/lab.sqlite"
    database.parent.mkdir()
    with sqlite3.connect(snapshot.resolve().as_uri()+"?mode=ro",uri=True) as source:
        with sqlite3.connect(database) as target:
            source.backup(target)

    from backend.api import app
    from backend.core import DB, db, rows
    from backend.autoplan import latest_probe

    assert DB.resolve() == database.resolve()
    client = TestClient(app,headers={"X-PI05":"1"})
    plans = json.loads(report.read_text())["opts"]
    api = "/api/v1"

    def post(path, body=None, expected=200):
        result = client.post(api+path,json=body)
        assert result.status_code == expected, (path, result.text[:300])
        return result.json()

    with db() as c:
        initial_jobs=len(rows(c,"jobs",-1))

    for mode in ("lora","full"):
        config = dict(plans[mode]["test"]["config"], name="AutoConfig API test", dataset="fixture1")
        post("/jobs/check", dict(config, dataset="history-2"), 422)
        post("/jobs/check", dict(config, warmup=config["steps"]), 422)
        post("/jobs/check", dict(config, batch=4), 422)
        with db() as c:
            assert len(rows(c,"jobs",-1)) == initial_jobs
        if mode=="lora":
            assert post("/jobs/check", config)["valid"]
        else:
            # Use the real current disk gate for the older /data volume.
            result = client.post(api+"/jobs/check",json=config)
            assert result.status_code == 200 or (result.status_code==422 and "磁盘余量" in result.text),result.text
            print("Full legacy storage preflight", result.json())
        job = post("/jobs",config)
        assert job["status"] == "draft"
        initial_jobs += 1
        if mode=="lora":
            queued = post("/jobs/"+job["id"]+"/start")
            assert queued["status"] == "queued"
            assert post("/jobs/"+job["id"]+"/stop")["status"]=="stopped"
        print("PASS dry-run, rejected invalid inputs and saved isolated draft",mode)
    for mode in ("lora","full"):
        model=next(x for x in client.get(api+"/models").json() if x["mode"]==mode and x.get("fixture"))
        endpoint="/models/"+model["id"]
        assert client.get(api+endpoint).json()["job"]==model["job"]
        assert post(endpoint+"/archive")["archived"]
        assert not post(endpoint+"/archive?archived=false")["archived"]
        step=model["step"]
        resumed=post(f"/jobs/{model['job']}/resume?step={step}&steps={step+2}")
        assert resumed["status"]=="draft" and resumed["config"]["resume"]==dict(job=model["job"],step=step)
        assert resumed["config"]["mode"]==mode
        print("PASS model details, archive, restore and resume request",mode,step)
    post("/models/base/archive",expected=422)
    # Exhaustive order check for the rule only. These records live in function scope.
    from backend.core import now
    args=dict(kind="probe",request={"dataset":"version-A","mode":"lora","fsdp":1},
              ended=now(),devices=["device-A"],trials=[{}])
    older=dict(args,status="completed")
    recent=dict(args,status="failed")
    def find(records):
        return latest_probe(records,"version-A","lora",1,["device-A"])
    assert find([recent,older]) is recent
    assert find([dict(recent,status="cancelled"),older]) is older
    assert find([dict(recent,devices=["device-B"]),older]) is older
    assert find([dict(recent,ended=now()-8*86400)]) is None
    print("PASS probe precedence, cancellation, device and expiry checks")


if __name__=="__main__":
    with TemporaryDirectory(prefix="lab-autoconfig-api-") as d:
        exercise(Path(sys.argv[1]),Path(sys.argv[2]),Path(d))
