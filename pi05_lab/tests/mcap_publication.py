"""Run on the LAB host. Isolate queue, versions and outputs. Never submit to the live API."""
import os, sqlite3, tempfile, sys
from pathlib import Path
from fastapi.testclient import TestClient

def check(root):
    origin=Path("/data/pi05-g1")
    os.environ["LAB_DATA"]=str(root)
    from backend.api import app
    from backend.core import db,get,write,DB,PRO
    from backend import worker
    assert DB.is_relative_to(root) and PRO.is_relative_to(root)
    with sqlite3.connect(DB.as_uri(),uri=True) as c:
        c.execute("ATTACH DATABASE ? AS live",(f"file:{origin}/database/lab.sqlite?mode=ro",))
        for table in ("captures","reviews","capture_queue"):
            c.execute(f"INSERT INTO main.{table} SELECT * FROM live.{table}")
    api=TestClient(app,headers={"X-PI05":"1"})
    cat=api.get("/api/v1/studio/catalog").json()
    refs=[]
    missing=[]
    denied=[]
    sessions={}
    for cap in cat["captures"]:
        if cap.get("source")!="mcap":continue
        for e in cap["episodes"]:
            if e["review"]["status"]!="approved":continue
            ref=dict(id=e["id"],rev=e["rev"])
            if e["publish_block"]: denied.append(ref)
            elif e["publish_check"]: missing.append(ref)
            else:
                refs.append(ref)
                sessions.setdefault(cap["session"],ref)
    print("regular, missing, blocked",len(refs),len(missing),len(denied),flush=True)
    spec=dict.fromkeys(("control","units","frame","gripper","source"),"隔离转换核查 · 未核实")
    mc=cat["mcap"]
    spec.update(name="QA ONLY",format=mc["format"],views=mc["views"],sync=mc["sync"],confirmed=True,items=list(sessions.values())[:3])
    def submit(code,**updates):
        r=api.post("/api/v1/studio/builds",json={**spec,**updates})
        assert r.status_code==code,(code,r.status_code,r.text[:300])
        print(r.status_code,r.text[:120],flush=True)
        return r.json()
    submit(422,confirmed=False)
    submit(422,units="待确认")
    submit(422,views={**mc["views"],"left":"right_hand","right":"left_hand"})
    submit(422,items=[refs[0],refs[0]])
    submit(422,items=[refs[0],dict(refs[1],rev=0)])
    submit(422,items=[refs[0],denied[0]])
    submit(422,items=[refs[0],missing[0]])
    submit(422,format="ebp",views={"base":"head"})
    submit(200,items=refs)
    submit(200,items=refs+missing,source_review_confirmed=True)
    key=submit(200)["id"]
    with db() as c:
        plan=get(c,"builds",key)
        assert plan["contract"]["axes"]==dict(state=list(range(8)),actions=list(range(8)))
    assert worker.PRO==PRO
    PRO.mkdir(parents=True)
    (root/"logs").mkdir()
    worker.T=str(origin/"environments/train/bin/python")
    os.environ["PYTHONPATH"]=str(origin/"environments/mcap-read")+os.pathsep+os.environ["PYTHONPATH"]
    # Worker child reads the actual frozen originals. Only the staged output lives in this test tree.
    del os.environ["LAB_DATA"]
    worker.studio(key)
    with db() as c:
        v=get(c,"versions",key)
        assert v["status"]=="ready"
        print("PASS",key,v["quality"]["frames"],v["quality"]["action_dim"],flush=True)
    write(root/"out.json",dict(key=key))

if __name__=="__main__":
    check(Path(tempfile.mkdtemp(dir=sys.argv[1],prefix="isolated-")))
