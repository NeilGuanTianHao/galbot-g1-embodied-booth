import asyncio, json, math, threading, re, mimetypes, os, time
from typing import Literal
import numpy as np
from fastapi import FastAPI,Request,HTTPException,APIRouter
from fastapi.responses import JSONResponse,FileResponse,StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel,Field,ConfigDict
from backend.core import *
from backend import upload, access, studio, vocabulary, autoapi
from backend.autoplan import verified_batch
from backend.worker import capacity, isolation_reason

app=FastAPI(title="PI0.5 LAB",version="1.1",redirect_slashes=False)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=["127.0.0.1","localhost","testserver"])
api=APIRouter(prefix="/api/v1")
init()
vocabulary.initialize()

@app.middleware("http")
async def local(request,call_next):
    origin=request.headers.get("origin")
    if origin and origin not in ("http://127.0.0.1:7860","http://localhost:7860"): return JSONResponse({"detail":"Origin denied"},403)
    if request.method not in ("GET","HEAD") and request.headers.get("x-pi05")!="1": return JSONResponse({"detail":"Missing X-PI05 header"},403)
    if int(request.headers.get("content-length","0"))>upload.CHUNK: return JSONResponse({"detail":"Too large"},413)
    if request.url.path.startswith("/api/") and not await asyncio.to_thread(access.allowed,request):
        return JSONResponse({"detail":"请登录或联系管理员调整权限"},403)
    response=await call_next(request)
    response.headers["X-Content-Type-Options"]="nosniff"
    response.headers["X-Frame-Options"]="DENY"
    response.headers["Referrer-Policy"]="no-referrer"
    return response

@app.exception_handler(ValueError)
async def bad(req,e): return JSONResponse({"detail":str(e)},422)
@app.exception_handler(KeyError)
async def missing(req,e): return JSONResponse({"detail":"Unknown identifier"},404)

class FileSpec(BaseModel):
    name:str
    size:int
    sha256:str
class Upload(BaseModel):
    name:str=Field(min_length=1,max_length=100)
    files:list[FileSpec]
@api.post("/uploads")
def create_upload(data:Upload):
    with db(True) as c: return upload.create(c,data.model_dump())
@api.get("/uploads")
def uploads():
    with db() as c: return rows(c,"uploads",100)
@api.get("/uploads/{i}")
def inspect_upload(i:str):
    with db() as c: return get(c,"uploads",i)
@api.put("/uploads/{i}/{idx}")
async def chunk(i:str,idx:int,offset:int,request:Request):
    buf=bytearray()
    async for part in request.stream():
        need(len(buf)+len(part)<=upload.CHUNK,"Chunk too large")
        buf.extend(part)
    def commit():
        with db(True) as c: return upload.append(c,i,idx,offset,buf)
    return await asyncio.to_thread(commit)
@api.post("/uploads/{i}/complete")
def finish(i:str):
    with db(True) as c:
        item=get(c,"uploads",i)
        need(item["status"]=="uploading" and item["offsets"]==[x["size"] for x in item["files"]],"文件未完整上传")
        item["status"]="verifying"
        put(c,"uploads",item)
        return queue(c,"publish",i)
@api.delete("/uploads/{i}")
def cancel(i:str):
    with db(True) as c:
        item=get(c,"uploads",i)
        need(item["status"] in ["uploading","failed","interrupted"] and not get(c,"versions",i,True),"已发布不能删除")
        need(re.fullmatch("[0-9a-f]{32}",i),"非法标识")
        for path in (D/"uploads"/i,RAW/i):
            if path.is_dir():
                for folder in [path,*path.rglob("*")]:
                    if folder.is_dir(): folder.chmod(0o750)
                shutil.rmtree(path)
        item["status"]="cancelled"
        return put(c,"uploads",item)

@api.get("/datasets")
def datasets():
    with db() as c: return rows(c,"versions")
@api.get("/datasets/{i}")
def dataset(i:str):
    with db() as c: item=get(c,"versions",i)
    root=RAW/i/"content" if item["kind"]=="upload" else PRO/i
    item["files"]=[str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()]
    return item
@api.get("/datasets/{i}/quality")
def quality(i:str):
    with db() as c: return get(c,"versions",i).get("quality")
@api.get("/datasets/{i}/preview")
def preview(i:str,file:str):
    with db() as c: item=get(c,"versions",i)
    if re.fullmatch(r"ep\d+-cam\d+\.jpg",file) and (PRO/i/file).is_file(): return FileResponse(PRO/i/file)
    root=(RAW/i/"content").resolve()
    path=(root/file).resolve()
    need(path.is_relative_to(root) and path.is_file() and path.suffix.lower() in [".mp4",".png",".jpg",".jpeg"],"Unsupported media")
    return FileResponse(path)
@api.get("/datasets/{i}/series/{ep}")
def series(i:str,ep:int):
    with db() as c: item=get(c,"versions",i)
    need(0<=ep<len(item["quality"]["episodes"]),"episode")
    with np.load(PRO/i/f"ep{ep}.npz",allow_pickle=False) as z:
        return {k:z[k][::max(1,len(z[k])//2000)].tolist() for k in z.files}
@api.post("/datasets/{i}/convert")
def convert(i:str):
    with db(True) as c:
        v=get(c,"versions",i)
        need(v["status"]=="stored","请使用未转换的数据版本")
        put(c,"versions",dict(v,status="converting"))
        return queue(c,"convert",i)

@api.post("/datasets/{i}/contract")
def contract(i:str,b:dict):
    with db(True) as c:
        v=get(c,"versions",i)
        need(v["kind"]=="upload" and v["status"]=="ready" and not v.get("contract"),"必须发布新版本")
        q=v["quality"]
        need(b.get("confirmed") is True and not q["source"].get("fixture"),"请人工核实真实语义")
        for k in ("control","frame","units","gripper","sync","source"):
            need(isinstance(b.get(k),str) and b[k].strip(),k)
        for key,dim in [("state_names","state_dim"),("action_names","action_dim")]:
            need(len(b[key])==q[dim] and len(set(b[key]))==q[dim] and (not q["source"][key] or b[key]==q["source"][key]),"字段顺序或维度不符")
        views=b["views"]
        need(views.get("base") and set(views)<=set(["base","left","right"]) and set(views.values())<=set(q["cameras"]) and len(set(views.values()))==len(views),"相机映射不合法")
        for key,wrong in (("left","right"),("right","left")): need(wrong not in views.get(key,"").lower(),"左右腕映射冲突")
        v["contract"]={k:b[k] for k in ["control","frame","units","gripper","sync","source","views","action_names","state_names"]}
        return put(c,"versions",v)

class Job(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)
    name:str=Field(min_length=1,max_length=96)
    dataset:str
    mode:Literal["lora","full"]
    gpus:list[int]
    fsdp:int
    batch:int=Field(ge=1,le=512)
    lr:float=Field(gt=0,le=.1)
    warmup:int=Field(ge=0,lt=30000)
    steps:int=Field(ge=1,le=10000000)
    save:int=Field(ge=1)
    validation:int=Field(ge=1)
    seed:int=Field(ge=0,le=2147483647)
    decay_steps:int=Field(default=30000,ge=1,le=10000000)
    decay_lr:float=Field(default=2.5e-6,ge=0,le=.1)
    clip:float=Field(default=1.0,gt=0,le=1000)
    save_best:bool=True
    early_stopping:bool=True
    warn_patience:int=Field(default=2,ge=1,le=10000)
    patience:int=Field(default=3,ge=1,le=10000)
    min_delta:float=Field(default=0,ge=0)

def capability(): return read(P/"reports/capabilities.json",{})
def validate_job(c,cfg):
    if cfg.get("early_stopping"):
        need(cfg.get("save_best"),"早停需要启用最佳快照")
        need(cfg["warn_patience"]<=cfg["patience"],"预警次数不能超过早停次数")
    cards=gpu()
    reason=isolation_reason(cards)
    need(not reason,reason)
    if not cfg.get("resume"):
        need(cfg["warmup"]<min(cfg["steps"],cfg.get("decay_steps",30000)),"预热必须小于训练及衰减步数")
        need(cfg.get("decay_lr",2.5e-6)<=cfg["lr"],"结束学习率不能超过峰值")
    v=get(c,"versions",cfg["dataset"])
    need(v["status"]=="ready" and v["kind"]!="history" and v.get("contract"),"数据未确认或仅供抽检")
    need(cfg["gpus"] in [[0],[0,1]] and cfg["fsdp"]==len(cfg["gpus"]) and cfg["batch"]%cfg["fsdp"]==0,"分片或 Batch Size 不兼容")
    profile=capability().get(cfg["mode"]+str(cfg["fsdp"]),{})
    need(profile.get("status")=="PASS","该模式尚未通过训练验收")
    need(cfg["batch"]<=profile["batch"] or verified_batch(c,v,cfg["mode"],cfg["fsdp"],cfg["batch"],cards),"超出已验证的 Batch Size")
    need(all(any(x["length"]>=50 and x["split"]==split for x in v["quality"]["episodes"]) for split in ("train","validation")),"训练集与验证集均需有完整 50 帧窗口")
    if v["kind"]=="studio":
        gate=read(P/"reports/studio-gates.json",{}).get(cfg["mode"]+str(cfg["fsdp"]),{})
        need(gate.get("status")=="PASS","屏蔽训练组合尚未通过实测")
        cfg.update(studio=True,manifest_sha256=v["manifest_sha256"])
    cfg.pop("qualification_dir",None)
    cfg.update(contract=v["contract"],fixture=v["kind"]=="fixture")
    return cfg

@api.post("/jobs/check")
def check_job(b:Job):
    with db() as c:cfg=validate_job(c,b.model_dump())
    capacity(cfg)
    return {"valid":True}

def create_job(c,cfg):
    cfg=validate_job(c,cfg)
    i=uid()
    folder=EX/i
    (folder/"evaluation").mkdir(parents=True)
    write(folder/"config.json",cfg)
    job=dict(id=i,status="draft",config=cfg)
    collect(c,job)
    return job
@api.post("/jobs")
def create(b:Job):
    with db(True) as c: return create_job(c,b.model_dump())
@api.post("/jobs/{i}/start")
def start(i:str):
    with db(True) as c:
        job=get(c,"jobs",i)
        need(job["status"]=="draft","任务状态已变更")
        cfg=job["config"]
        if cfg.get("retention"):
            need(read(EX/i/"config.json")==cfg,"草稿与磁盘配置不一致")
            need(validate_job(c,dict(cfg))==cfg,"数据版本或动作契约有变更，请重新核验")
        if cfg["batch"]>capability()[cfg["mode"]+str(cfg["fsdp"])]["batch"]:
            validate_job(c,dict(cfg))
        capacity(cfg)
        job["status"]="queued"
        collect(c,job)
        return queue(c,"train",i)
@api.post("/jobs/{i}/stop")
def stop(i:str):
    with db(True) as c:
        job=get(c,"jobs",i)
        need(job["status"] in ["queued","running","starting"],"当前状态无法停止")
        job["status"]="stopped" if job["status"]=="queued" else "stopping"
        collect(c,job)
        return job
@api.post("/jobs/{i}/resume")
def resume(i:str,step:int,steps:int):
    with db(True) as c:
        get(c,"checkpoints",f"{i}-{step}")
        job=get(c,"jobs",i)
        need(step<steps<=10000000,"新步数需大于恢复步数")
        if job["config"].get("retention"):
            need(job["status"] in ("completed","failed","interrupted","stopped"),"请等待源实验结束后恢复")
            need(steps==job["config"]["steps"],"GRASP V2 恢复沿用原来的步数上限")
            proof=read(EX/i/f"verified-{step}.json")
            need(proof and proof.get("step")==step,"缺少完整性记录")
            snapshot=read(EX/i/"checkpoints"/str(step)/"assets/lab_state.json")
            need(snapshot and not snapshot["guard"]["early_stop"],"该点已满足早停条件或缺少早停状态")
        cfg=dict(job["config"],steps=steps,name=job["config"]["name"]+f" · {step}↗",resume=dict(job=i,step=step))
        for k in ("save_best","early_stopping","patience","warn_patience","min_delta"):
            cfg.setdefault(k,Job.model_fields[k].default)
        return create_job(c,cfg)
@api.get("/jobs")
@api.get("/experiments")
def jobs():
    with db() as c: result=rows(c,"jobs")
    return [with_history(j) for j in result]
@api.get("/jobs/{i}")
@api.get("/experiments/{i}")
def job(i:str):
    with db() as c: j=get(c,"jobs",i)
    return dict(with_history(j),metadata=read(EX/i/"metadata.json"),evaluations=[read(p) for p in (EX/i/"evaluation").glob("*.json")])
@api.get("/jobs/{i}/logs")
def logs(i:str,offset:int=-1):
    with db() as c: j=get(c,"jobs",i)
    path=EX/i/"train.log"
    if not path.is_file(): return {"log":j.get("error",""),"offset":0}
    with path.open("rb") as f:
        f.seek(max(0,path.stat().st_size-65536) if offset<0 else offset)
        return dict(log=f.read(65536).decode(errors="replace"),offset=f.tell())
@api.get("/experiments/{i}/metrics")
def metrics(i:str,chart:bool=False):
    with db() as c:
        j=get(c,"jobs",i)
        if chart:
            end=j.get("last",{}).get("step",0)
            return chart_metrics(i,end)
        return [json.loads(x[0]) for x in c.execute("SELECT doc FROM metrics WHERE json_extract(doc,'$.job')=? ORDER BY created",(i,))]
@api.get("/compare")
def compare(ids:str):
    need(len(ids.split(","))<=12,"最多十二个实验")
    return [dict(job=job(i),metrics=metrics(i)) for i in ids.split(",")]
from backend import assessment
api.include_router(assessment.router)
@api.get("/models")
def models():
    with db() as c: return rows(c,"models")
@api.get("/models/{i}")
def model(i:str):
    with db() as c: return get(c,"models",i)
@api.post("/models/{i}/archive")
def archive(i:str,archived:bool=True):
    with db(True) as c:
        m=get(c,"models",i)
        need(i!="base","Base 只读")
        return put(c,"models",dict(m,archived=archived))
@api.post("/models/{i}/export")
def export(i:str):
    with db(True) as c:
        get(c,"models",i)
        v=put(c,"exports",dict(id=uid(),model=i,status="queued"))
        queue(c,"export",v["id"])
        return v
@api.post("/models/{i}/trials")
def attach_trials(i:str,version:str):
    """Only a reviewed, immutable run record may contribute to physical success."""
    with db(True) as c:
        m=get(c,"models",i)
        need(m["mode"]!="base" and not m.get("fixture"),"拒绝为 Base 或 Fixture 登记实机结果")
        v=get(c,"versions",version)
        need(v["kind"]=="upload","必须引用已上传的实机测试记录")
        p=RAW/version/"content"/"real_trials.json"
        need(p.is_file(),"缺少 real_trials.json")
        report=read(p)
        need(report["checkpoint"]==i and report["robot"]=="galbot_g1" and report["reviewed"] is True,"实测记录与模型不符")
        entries=report["trials"]
        need(isinstance(entries,list) and 0<len(entries)<=100000,"无有效实测记录")
        for e in entries:
            need(all(isinstance(e.get(k),str) and e[k].strip() for k in ("id","timestamp","source")) and type(e.get("success")) is bool,"实测记录不完整")
        need(len({e["id"] for e in entries})==len(entries),"重复实测记录")
        need(not m.get("physical"),"该 Checkpoint 已绑定实测报告")
        m["physical"]={"source":version,"success":sum(int(e["success"]) for e in entries),"count":len(entries)}
        event(c,"physical report attached "+i+" "+version)
        return put(c,"models",m)

@api.get("/exports")
def exports():
    with db() as c: return rows(c,"exports")
@api.get("/exports/{i}/download")
def download(i:str):
    with db() as c: need(get(c,"exports",i)["status"]=="ready","尚未完成")
    return FileResponse(D/"exports"/i/"model.tar",filename=f"pi05-{i}.tar")
@api.get("/system")
def status():
    snapshot=system()
    profiles=capability()
    for key,profile in profiles.items():
        profile["available"]=False
        if profile["status"]!="PASS":
            profile["blocked_by"]=profile.get("reason","尚未验证")
            continue
        try:
            n=int(key[-1])
            capacity(dict(gpus=list(range(n)),mode=key[:-1],steps=1,save=1),cards=snapshot["gpu"])
            profile["available"]=True
        except (ValueError,TypeError) as e:
            profile["blocked_by"]=str(e)
    studio_profiles={}
    for key,p in profiles.items():
        q=studio_profiles[key]=dict(p)
        try:
            n=int(key[-1])
            capacity(dict(gpus=list(range(n)),mode=key[:-1],steps=1,save=1,studio=True),cards=snapshot["gpu"])
            q["available"]=q["status"]=="PASS"
            if q["available"]: q.pop("blocked_by",None)
        except (ValueError,TypeError) as exc: q.update(available=False,blocked_by=str(exc))
    return dict(snapshot,studio_profiles=studio_profiles,studio_gates=read(P/"reports/studio-gates.json",{}),capability=profiles,isolation=isolation_reason(snapshot["gpu"]))
@api.get("/events")
async def stream():
    async def send():
        while True:
            snap=await asyncio.to_thread(status)
            with db() as c: snap.update(jobs=rows(c,"jobs",100),events=rows(c,"events",8))
            yield "data: "+json.dumps(snap)+"\n\n"
            await asyncio.sleep(3)
    return StreamingResponse(send(),media_type="text/event-stream",headers={"Cache-Control":"no-store"})
from backend import runtime
api.include_router(runtime.router)
api.include_router(autoapi.router)
api.include_router(access.router)
api.include_router(studio.router)
app.include_router(api)
app.mount("/",StaticFiles(directory=P/"frontend/dist",html=True,check_dir=False),name="ui")
