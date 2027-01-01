"""Run against local FastAPI, using only synthetic files and a Fixture checkpoint."""
import httpx,time,json,hashlib,pathlib,sys,io,zipfile
base="http://127.0.0.1:7860/api/v1/"
client=httpx.Client(base_url=base,headers={"X-PI05":"1"},timeout=60,trust_env=False)
result={}
def call(path,data=None,m="GET",**kw):
    r=client.request(m,path,json=data,**kw)
    assert r.is_success,(path,r.status_code,r.text[:500])
    return r.json()
def wait(path,states):
    for _ in range(800):
        v=call(path)
        if v["status"] in states: return v
        if v["status"]=="failed": raise ValueError(str(v)[:500])
        time.sleep(1)
    raise TimeoutError(path)
def push(name,buf,broken=False):
    body=dict(name=name,files=[dict(name=name,size=len(buf),sha256="0"*64 if broken else hashlib.sha256(buf).hexdigest())])
    i=call("uploads",body,"POST")["id"]
    p="uploads/"+i
    half=len(buf)//2
    for n,(offset,part) in enumerate([(0,buf[:half]),(half,buf[half:])]):
        again=call("uploads",body,"POST")
        assert again["id"]==i and again["offsets"]==[offset]
        call(p+"/0?offset="+str(offset),m="PUT",content=part)
    call(p+"/complete",m="POST")
    return i
if sys.argv[1]=="upload":
    import tempfile
    root=pathlib.Path("/data/pi05-g1/datasets/fixtures/synthetic-v1")
    b=io.BytesIO()
    with zipfile.ZipFile(b,"w") as z:
        for f in root.iterdir(): z.write(f,f.name)
    i=push("software-fixture.zip",b.getvalue())
    wait("uploads/"+i,["published"])
    call("datasets/"+i+"/convert",m="POST")
    ds=wait("datasets/"+i,["ready"])
    assert ds["quality"]["frames"]==192
    result.update(dataset=i,sha256="PASS",resume="PASS",conversion="PASS")
    for name,broken in [("bad-sha.json",True),("unsafe.zip",False)]:
        b=io.BytesIO()
        with zipfile.ZipFile(b,"w") as z:z.writestr("../blocked.json","{}")
        u=push(name,b'{"k":1}' if broken else b.getvalue(),broken)
        rec=wait("uploads/"+u,["failed"])
        result[name]=rec["error"]
        call("uploads/"+u,m="DELETE")
    assert client.delete("uploads/"+i).status_code==422
    assert client.post("jobs",json=dict(name="Full",mode="full",dataset="fixture1",gpus=[0],fsdp=1,batch=1,lr=.000025,warmup=1000,steps=3,save=3,validation=3,seed=42)).status_code==422
    result["full_gate"]="PASS"
else:
    original=next(j for j in call("jobs") if j["config"]["name"]=="G1 IO • Fixture QA" and j["status"]=="completed")
    i=call("jobs/"+original["id"]+"/resume?step=6&steps=25",m="POST")["id"]
    call("jobs/"+i+"/start",m="POST")
    wait("jobs/"+i,["running"])
    for _ in range(350):
        if call("jobs/"+i).get("last"): break
        time.sleep(.4)
    call("jobs/"+i+"/stop",m="POST")
    v=wait("jobs/"+i,["stopped"])
    assert 6<v["last"]["step"]<25
    result.update(job=i,step=v["last"]["step"],resume="PASS",normal_stop="PASS")
result["status"]="PASS"
print(result)
pathlib.Path("reports/live-"+sys.argv[1]+".json").write_text(json.dumps(result,indent=2))
