"""Run with Web python against an isolated synthetic v3 inbox. No live DB."""
import os,sys,tempfile
from pathlib import Path
with tempfile.TemporaryDirectory() as tmp:
    os.environ.update(LAB_DATA=tmp,STUDIO_INBOX=str(Path(sys.argv[1]).resolve()))
    from backend.core import *
    from backend import api,worker
    from fastapi.testclient import TestClient
    import secrets
    assert D==Path(tmp)
    (D/"logs").mkdir()
    PRO.mkdir(parents=True)
    worker.T="/data/pi05-g1/environments/train/bin/python"
    cap=read(Path(sys.argv[2]))
    assert cap["session"]=="fixture" and len(cap["episodes"])==3
    cap.update(repo="simulation/only",session="synthetic-001")
    with db(True) as c: put(c,"captures",cap)
    def client(): return TestClient(api.app,headers={"X-PI05":"1"})
    def call(c,route,b=None,status=200):
        r=c.request("GET" if b is None else "POST","/api/v1/"+route,json=b)
        assert r.status_code==status,(route,r.status_code,r.text[:300])
        return r.json()
    admin=client()
    guest=client()
    def setup(name,role):
        p=secrets.token_hex(20)
        call(admin,"access/members",dict(name=name,role=role,password=p))
        c=client()
        call(c,"access/login",dict(name=name,password=p))
        return c
    setup("owner","admin")
    viewer=setup("viewer","viewer")
    editor=setup("editor","reviewer")
    trainer=setup("trainer","trainer")
    call(guest,"studio/catalog",status=403)
    call(viewer,"studio/reviews",{},403)
    call(editor,"studio/builds",{},403)
    call(editor,"jobs",{},403)
    call(trainer,"studio/reviews",{},403)
    call(editor,"access/members",{},403)
    print("PASS roles, login and session isolation")
    call(viewer,"studio/directories",status=403)
    call(editor,"studio/directories",status=403)
    call(editor,"studio/imports",{},403)
    tags=call(editor,"studio/catalog")["tags"]
    assert len(tags)==5 and tags[0]["actions"]==["left_arm","left_gripper"]
    label=call(editor,"studio/tags",dict(name="fixture",state=list(api.studio.PARTS),actions=["left_arm","left_gripper","right_gripper"],task="Synthetic only"))
    print("PASS server ACL, presets, tag creation")
    eps=call(editor,"studio/catalog")["captures"][0]["episodes"]
    assert len(call(viewer,"studio/episodes/"+eps[0]["id"])["series"]["action"])==66
    vid=viewer.get("/api/v1/studio/media/"+eps[0]["id"]+"/0",headers={"Range":"bytes=0-20"})
    assert vid.status_code==206 and len(vid.content)==21
    print("PASS episode, series and MP4 byte ranges")
    def edit(e,**extra):
        r=dict(e["review"],status="approved",task="Synthetic only",tags=["fixture"],result="success",note="isolated test",
               segments=[dict(start=3,end=63)])
        return dict(id=e["id"],rev=0,tag_id=label["id"],tag_rev=label["rev"],review={**r,**extra})
    def send(items,status=422):
        return call(editor,"studio/reviews",dict(reason="test",items=items),status)
    send([edit(eps[2])])
    send([{**edit(eps[0],tags=[tags[1]["name"]]),"tag_id":tags[1]["id"],"tag_rev":1}])
    send([{**edit(eps[0]),"tag_rev":0}])
    send([edit(eps[0],segments=[dict(start=3,end=63,task="4-12174")])])
    send([edit(eps[0],segments=[dict(start=0,end=48)])])
    send([edit(eps[0]),edit(eps[1],segments=[dict(start=0,end=60),dict(start=52,end=65)])])
    docs=send([edit(eps[0]),edit(eps[1])],200)
    send([edit(eps[0])])
    print("PASS QA, mask, placeholder, crop boundaries, atomic bulk edit, stale revision")
    hist=call(editor,"studio/episodes/"+eps[0]["id"])["history"]
    assert len(hist)==1 and hist[0]["author"]=="editor"
    spec=dict(name="isolated synthetic",items=[dict(id=e["id"],rev=1) for e in docs],
              views=dict(base="observation.images.head",left="observation.images.left_hand",right="observation.images.right_hand"),
              control="synthetic",frame="test",units="test",gripper="test",sync="frame index",source="synthetic",confirmed=True)
    for patch in [dict(confirmed=False),dict(views=dict(base="observation.images.left_hand")),dict(items=[spec["items"][0]]*2)]:
        call(trainer,"studio/builds",{**spec,**patch},422)
    with db(True) as c: put(c,"captures",dict(cap,purpose="history"))
    call(trainer,"studio/builds",spec,422)
    with db(True) as c: put(c,"captures",cap)
    print("PASS history excluded from builds")
    path="studio/captures/"+cap["id"]+"/membership"
    remove=dict(removed=True,revision=0)
    for user in [viewer,editor,trainer]: call(user,path,remove,403)
    call(admin,path,remove)
    call(admin,path,remove,409)
    # A new QA pass may overwrite the capture. Membership must remain unchanged.
    with db(True) as c: put(c,"captures",cap)
    init()
    cat=call(editor,"studio/catalog")
    assert not cat["captures"] and cat["removed"][0]["id"]==cap["id"]
    send([{**edit(eps[0]),"rev":1}],409)
    call(trainer,"studio/builds",spec,409)
    call(admin,path,dict(removed=False,revision=1))
    assert call(editor,"studio/catalog")["captures"][0]["episodes"][0]["rev"]==1
    assert call(editor,"studio/episodes/"+eps[0]["id"])["history"]==hist
    print("PASS admin only, stale queue revision, QA rescan, review and build gates, exact restore")
    i=call(trainer,"studio/builds",spec)["id"]
    frozen=call(viewer,"studio/builds/"+i)
    call(admin,path,dict(removed=True,revision=2))
    assert call(viewer,"studio/builds/"+i)==frozen
    with db() as c: task=rows(c,"tasks")[0]
    worker.run(task)
    v=call(admin,"datasets/"+i)
    assert v["status"]=="ready",v.get("error")
    assert v["quality"]["frames"]==120 and {x["split"] for x in v["quality"]["episodes"]}=={"train","validation"}
    assert v["contract"]["axes"]["actions"]==list(range(7))+[14,15]
    worker.guard_dataset(dict(studio=True,dataset=i,manifest_sha256=v["manifest_sha256"]))
    print("PASS frozen build, official readback, SHA256, train+validation, 120 frames")
    for mode in ("full","lora"):
        for n in (1,2):
            cfg=dict(name="isolated studio admission only",mode=mode,dataset=i,steps=2,
                     save=2,validation=2,gpus=list(range(n)),fsdp=n,batch=n,seed=42,lr=.000025,warmup=1000)
            draft=call(trainer,"jobs",cfg)
            assert draft["config"]["studio"] and draft["config"]["manifest_sha256"]==v["manifest_sha256"]
            assert call(trainer,"jobs/"+draft["id"]+"/start",{})["status"]=="queued"
            print("PASS isolated Studio admission",mode,n,"queued only")
    assert call(viewer,"studio/builds/"+i)["items"][0]["review"]["task"]=="Synthetic only"
    call(admin,path,dict(removed=False,revision=3))
    print("PASS frozen publication while removed")
    review=edit(eps[0],task="New revision")
    review["rev"]=1
    send([review],200)
    assert call(viewer,"studio/builds/"+i)["items"][0]["review"]["task"]=="Synthetic only"
    call(trainer,"studio/builds",spec,422)
    print("PASS published revision isolated from later edits")
    call(admin,"access/members",dict(name="editor",enabled=False,role="reviewer"))
    call(editor,"studio/catalog",status=403)
    print("PASS account revocation")
    for p in [PRO/i,*(PRO/i).rglob("*")]:
        if p.is_dir(): p.chmod(0o750)
