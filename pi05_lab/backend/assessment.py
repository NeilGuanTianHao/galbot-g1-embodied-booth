"""Evaluation API. Trial records are append-only; no robot or training commands."""
from collections import Counter
from datetime import datetime
from typing import Literal
from fastapi import APIRouter, Request
from pydantic import BaseModel, Field, ConfigDict
from backend.core import *

router=APIRouter(prefix="/models/evaluation")
ROOT=D/"assessments"
STAGES=("reach","grasp","lift","finish")
ACTIVE=("queued","running","cancelling")

def interval(ok,n):
    if not n:return dict(total=0,success=0,failure=0,rate=None,ci=None,status="NOT_EVALUATED")
    z=1.959963984540054
    p=ok/n
    d=1+z*z/n
    mid=(p+z*z/(2*n))/d
    half=z*(p*(1-p)/n+z*z/(4*n*n))**.5/d
    return dict(total=n,success=ok,failure=n-ok,rate=p,ci=[max(0,mid-half),min(1,mid+half)],status="EVALUATED")

def rates(data):
    counts=Counter(x["outcome"] for x in data)
    n=len(data)
    result={"failure_stages":{x:counts[x] for x in STAGES},"overall":interval(counts["success"],n)}
    entered=n
    for stage in STAGES:
        passed=entered-counts[stage]
        if stage!="finish":result[stage]=dict(all=interval(passed,n),conditional=interval(passed,entered))
        entered=passed
    return result

def trend(points):
    best=None
    streak=0
    result=[]
    for m in sorted(points,key=lambda x:x["step"]):
        v=m["validation_loss"]
        t=m.get("train_eval_loss")
        r=dict(step=m["step"],validation_loss=v,train_eval_loss=t,gap=v-t if t is not None else None)
        streak=streak+1 if result and v>result[-1]["validation_loss"] else 0
        r["rising"]=streak>=2
        r["overfit"]=bool(r["rising"] and t is not None and result[-2]["train_eval_loss"] is not None and t<result[-2]["train_eval_loss"])
        if not best or v<best["validation_loss"]:best=r
        result.append(r)
    if best:best["best"]=True
    return result

@router.get("/history/{job}")
def history(job:str):
    with db() as c:
        get(c,"jobs",job)
        ms=[json.loads(d) for d, in c.execute("""SELECT doc FROM metrics WHERE id>=? AND id<? AND instr(doc,'"validation_loss"')>0""",(job+"-",job+"."))]
    return trend([x for x in ms if x.get("validation_loss") is not None])

def registered(c,i):
    m=get(c,"models",i)
    need(m.get("job") and not m.get("fixture"),"请选择正式训练 Checkpoint")
    return m

def checkpoint(c,i):
    m=registered(c,i)
    job=get(c,"jobs",m["job"])
    need(job["status"] in ("completed","stopped"),"仅对已结束任务的快照进行评估")
    path=(EX/m["job"]/"checkpoints"/str(m["step"])).resolve()
    need(path==Path(m["path"]).resolve() and (path/"params").is_dir() and (path/"_CHECKPOINT_METADATA").is_file(),"快照已轮替或不完整")
    need(read(EX/m["job"]/"config.json")["dataset"]==m["dataset"],"数据版本不一致")
    return m

class Selection(BaseModel):
    models:list[str]=Field(min_length=1,max_length=6)

@router.post("/runs")
def submit(b:Selection):
    out=[]
    with db(True) as c:
        for i in dict.fromkeys(b.models):
            m=checkpoint(c,i)
            need(not any(x["model"]==i and x["status"] in ACTIVE for x in rows(c,"assessments",-1)),"该快照正在排队或运行")
            r=dict(id=uid(),model=i,job=m["job"],step=m["step"],path=m["path"],dataset=m["dataset"],status="queued")
            out.append(put(c,"assessments",r))
            event(c,"evaluation queued "+i)
    return out

@router.get("/runs")
def runs():
    with db() as c: records=rows(c,"assessments",100)
    for x in records:
        x["progress"]=read(ROOT/x["id"]/"progress.json")
    return records

@router.get("/runs/{i}/report")
def report(i:str):
    with db() as c:r=get(c,"assessments",i)
    need(r["status"]=="completed","任务尚未完成")
    folder=ROOT/r["id"]
    return dict(run=r,manifest=read(folder/"manifest.json"),metrics=read(folder/"result.json"))

@router.post("/runs/{i}/cancel")
def cancel(i:str):
    with db(True) as c:
        r=get(c,"assessments",i)
        need(r["status"] in ACTIVE,"任务已结束")
        return put(c,"assessments",dict(r,status="cancelled" if r["status"]=="queued" else "cancelling"))

class Trial(BaseModel):
    model_config=ConfigDict(extra="forbid",str_strip_whitespace=True)
    model:str
    environment:Literal["simulation","physical"]
    trial_id:str=Field(min_length=1,max_length=100,pattern=r"^[^/\\?#]+$")
    protocol:str=Field(min_length=1,max_length=100)
    outcome:Literal["reach","grasp","lift","finish","success"]
    source:str=Field(min_length=1,max_length=400)
    timestamp:datetime
    note:str=Field(default="",max_length=500)

@router.post("/trials")
def record(t:Trial,request:Request):
    need(t.timestamp.tzinfo and 0<t.timestamp.timestamp()<=now()+60,"测试时间需含时区且不能在未来")
    with db(True) as c:
        registered(c,t.model)
        i=t.environment+":"+t.trial_id
        need(not get(c,"bench_trials",i,True),"试验编号已存在")
        r=put(c,"bench_trials",dict(id=i,author=request.state.user["id"],**t.model_dump(mode="json")))
        event(c,"trial "+i+" "+t.model)
        return r

@router.post("/trials/{i}/review")
def review(i:str,request:Request):
    need(request.state.user["role"]=="admin","需管理员核实证据")
    with db(True) as c:
        t=get(c,"bench_trials",i)
        need(not t.get("reviewer"),"请勿重复审核")
        event(c,"review "+i)
        return put(c,"bench_trials",dict(t,reviewer=request.state.user["id"],reviewed=now()))

@router.get("/compare")
def compare(ids:str,protocol:str="",verified:bool=False):
    keys=list(dict.fromkeys(ids.split(",")))
    need(1<=len(keys)<=6,"请选择 1–6 个快照")
    out=[]
    with db() as c:
        trials=[x for x in rows(c,"bench_trials",-1) if x["model"] in keys]
        runs=rows(c,"assessments",-1)
        protocols=sorted({t["protocol"] for t in trials})
        selected=protocol or (protocols[0] if protocols else "")
        for i in keys:
            m=registered(c,i)
            metric=get(c,"metrics",i,True) or {}
            job=get(c,"jobs",m["job"])
            t=metric.get("train_eval_loss")
            v=metric.get("validation_loss")
            a=next((x for x in runs if x["model"]==i and x["status"]=="completed"),None)
            data=[x for x in trials if x["model"]==i and x["protocol"]==selected and (not verified or x.get("reviewer"))]
            out.append(dict(model=i,job=m["job"],dataset=m["dataset"],name=job["config"]["name"],step=m["step"],
                training=dict(train_eval_loss=t,validation_loss=v,gap=v-t if v is not None and t is not None else None,
                              protocol=job["config"].get("sampling_protocol","episode-start"),lr=metric.get("lr"),loss=metric.get("loss")),
                run=a,offline=read(ROOT/a["id"]/"result.json") if a else None,
                closed={env:rates([x for x in data if x["environment"]==env]) for env in ("simulation","physical")}))
    return dict(models=out,protocols=protocols,protocol=selected,trials=sorted((x for x in trials if x["protocol"]==selected),key=lambda x:bool(x.get("reviewer")))[:100])

