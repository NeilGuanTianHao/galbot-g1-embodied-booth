"""Operator-facing routes. No action/enable endpoints."""
from fastapi import APIRouter,Request
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field,ConfigDict
from backend.shadow_worker import *
from collections import deque
from typing import Literal
import csv,io,math,bisect

from functools import lru_cache
import xml.etree.ElementTree as ET

@lru_cache
def velocity_limits():
    robot=ET.parse(P/"configs/g1-description/urdf/galbot_one_golf_fixed_base.urdf")
    return [float(robot.find(f'.//joint[@name="left_arm_joint{n}"]/limit').get("velocity")) for n in range(1,8)]

def transitions(pred):
    limits=velocity_limits()
    angles=[pred["state"]]+pred["action"]
    speeds=[[abs(a[k]-b[k])*30 for k in range(7)] for a,b in zip(angles,angles[1:])]
    return dict(initial=[j+1 for j in range(7) if speeds[0][j]>limits[j]],
                later=sum(any(v>limit for v,limit in zip(row,limits)) for row in speeds[1:]),
                limits=limits,initial_speed=speeds[0])

router=APIRouter(prefix="/runtime")
class Spec(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    gpu:int=Field(ge=0,le=1)
    step:int
    duration:int=Field(ge=10,le=180)
    readonly:bool

def session(i):
    with db() as c:return get(c,"runtime",i)

@router.get("")
def catalog():
    with db() as c:
        return dict(steps=[x for x in STEPS if valid(c,x)],job=JOB,sessions=rows(c,"runtime",100),live=LIVE,control=False)

@router.post("")
def create(b:Spec,request:Request):
    need(b.readonly and b.step in STEPS,"只允许 PUT 只读推理")
    available(b.gpu)
    with db(True) as c:
        need(valid(c,b.step),"模型不可用")
        need(not evaluating(c),"离线评估中")
        need(not shadow_busy(c),"已有真机测试")
        need(not c.execute("SELECT 1 FROM tasks WHERE json_extract(doc,'$.kind') IN ('train','autoconfig') AND json_extract(doc,'$.status') IN ('running','queued') LIMIT 1").fetchone(),"后台正在执行 GPU 任务")
        need(0<=now()-read(ROOT/"heartbeat.json",{}).get("time",0)<5,"推理服务未就绪")
        i=uid()
        (ROOT/i).mkdir(mode=0o700)
        r=put(c,"runtime",dict(id=i,job=JOB,status="queued",user=request.state.user["id"],**b.model_dump()))
        event(c,"G1 shadow · "+i)
        return r

@router.post("/{i}/stop")
def stop(i:str):
    with db(True) as c:
        r=get(c,"runtime",i)
        if r["status"] in LIVE:
            (ROOT/i/"stop").touch()
            return put(c,"runtime",dict(r,status="stopping"))
        return r

class Note(BaseModel):
    text:str=Field(min_length=1,max_length=500)
    verdict:Literal["review","reject","consistent"]

@router.post("/{i}/review")
def note(i:str,b:Note,request:Request):
    with db(True) as c:
        r=get(c,"runtime",i)
        need(r["status"] not in LIVE and b.text.strip(),"结束后填写影子观察记录")
        entry=dict(time=now(),user=request.state.user["id"],**b.model_dump())
        return put(c,"runtime",dict(r,notes=r.get("notes",[])+[entry]))

@router.get("/{i}/frames/{n}")
def frame(i:str,n:int):
    session(i)
    path=ROOT/i/f"{n}.jpg"
    if not path.is_file():raise KeyError(n)
    return FileResponse(path,media_type="image/jpeg",headers={"Cache-Control":"private, no-store"})

@router.get("/{i}/records/{kind}")
def download(i:str,kind:Literal["frames","predictions"]):
    need(session(i)["status"] not in LIVE,"请等待结束")
    path=ROOT/i/(kind+".jsonl")
    if not path.is_file():raise KeyError(kind)
    return FileResponse(path,filename=i+"-"+path.name,headers={"Cache-Control":"no-store"})

def recent(path):
    if not path.is_file():return []
    with path.open('rb') as f:
        size=f.seek(0,2)
        f.seek(max(0,size-100000))
        if size>100000:f.readline()
        return [json.loads(line) for line in f if line.endswith(b'\n')][-45:]

@router.get("/{i}")
def detail(i:str,index:int=0):
    r=session(i)
    p=ROOT/i
    pred=read(p/"prediction.json")
    f=read(p/"frame.json")
    history=recent(p/"frames.jsonl")
    if index:
        need(r["status"] not in LIVE,"测试中")
        idx=list(records(p/"index.jsonl"))
        need(1<=index<=len(idx),"无此预测")
        n,pos=idx[index-1]
        with (p/"predictions.jsonl").open("rb") as fp:
            fp.seek(pos)
            pred=json.loads(fp.readline())
        need(pred["frame"]==n,"预测索引不一致")
        history=[x for x in records(p/"frames.jsonl") if n-30<=x["frame"]<=n+22]
        f=next(x for x in history if x["frame"]==n)
    if pred:
        pred["transitions"]=transitions(pred)
        if "guard" not in pred and r["status"]=="completed":
            cached=ROOT/"guard-v1"/i
            entry=read(cached/f"{int(pred['frame'])}.json",{})
            if entry and str(entry["clock"])==str(pred["clock"]):
                pred["guard"]=entry["guard"]
                r["guard_summary"]=read(cached/"summary.json")
        if not f or f["frame"]!=pred["frame"]:
            f=next((x for x in history if x["frame"]==pred["frame"]),None)
            if f is None:
                f=next(x for x in records(p/"frames.jsonl") if x["frame"]==pred["frame"])
    if f:
        f=dict(f,joint_ns=str(f["joint_ns"]),clock={k:str(v) for k,v in f["clock"].items()})
    log=p/"gpu.log"
    return dict(session=r,time=now(),frame=f,pred=pred,stage=read(p/"stage.json"),ready=read(p/"ready.json"),
                history=[[round((x["joint_ns"]-int(pred["clock"] if pred else f["joint_ns"]))/1e6),*x["state"]] for x in history] if f else [],
                log=log.read_text(errors="replace")[-1400:] if log.is_file() else "")

class Reference(BaseModel):
    source:str=Field(min_length=3,max_length=150)
    csv:str=Field(min_length=10,max_length=500000)

def pair(frames,raw):
    reader=csv.DictReader(io.StringIO(raw))
    need(reader.fieldnames==['timestamp_ns','position'],"需要 timestamp_ns,position")
    points=[]
    for row in reader:
        need(len(row)==2 and all(row.values()),"CSV 列数异常")
        ts=int(row["timestamp_ns"])
        pos=float(row["position"])
        need(ts>0 and math.isfinite(pos) and (not points or ts>points[-1][0]),"时间非递增或数值异常")
        points.append((ts,pos))
    stamps=[v[0] for v in points]
    matched=[]
    used=set()
    for f in frames:
        j=bisect.bisect_left(stamps,f["joint_ns"])
        opts=[k for k in (j-1,j) if 0<=k<len(stamps) and k not in used]
        if not opts:continue
        k=min(opts,key=lambda k:abs(stamps[k]-f["joint_ns"]))
        dt=abs(stamps[k]-f["joint_ns"])/1e6
        if dt>12:continue
        used.add(k)
        matched.append([f["state"][7]*1000,points[k][1],dt])
    need(len(matched)>=5,"同一时钟下 ±12 ms 的配对不足 5 个")
    x,y,skew=zip(*matched)
    need(len(set(round(a) for a in x))>=5 and max(y)-min(y)>=60,"开度覆盖不足，无法评估映射")
    mx,my=statistics.mean(x),statistics.mean(y)
    slope=sum((a-mx)*(b-my) for a,b in zip(x,y))/sum((a-mx)**2 for a in x)
    bias=my-slope*mx
    residual=max(abs(a*slope+bias-b) for a,b in zip(x,y))
    return dict(count=len(x),slope=slope,bias=bias,max_residual=residual,max_skew=max(skew),
                support_mm=[min(x),max(x)],consistent=slope>0 and residual<=3,applied=False)

@router.post("/{i}/mapping")
def mapping(i:str,b:Reference,request:Request):
    need(session(i)["status"] not in LIVE,"请等待结束")
    result=pair(records(ROOT/i/"frames.jsonl"),b.csv)
    ref=uid()
    write(ROOT/i/(ref+".json"),b.model_dump())
    with db(True) as c:
        r=get(c,"runtime",i)
        entry=dict(id=ref,source=b.source,user=request.state.user["id"],time=now(),**result)
        put(c,"runtime",dict(r,mappings=r.get("mappings",[])+[entry]))
    return entry
