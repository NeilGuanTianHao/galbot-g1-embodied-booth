"""AutoConfig API. Recommendation, stress testing and training are separate operations."""
from collections import Counter
from typing import Literal
from fastapi import APIRouter, Request
from pydantic import BaseModel,Field,ConfigDict
from backend.core import db,rows,get,put,uid,queue,need,now,event
from backend.autoprobe import limits,eligible

router=APIRouter(prefix="/autoconfig")
class Options(BaseModel):
    model_config=ConfigDict(extra="forbid")
    dataset:str=Field(min_length=1,max_length=128)
    strategy:Literal["fast","balanced","quality"]="balanced"
    mode:Literal["auto","full","lora"]="auto"
    fsdp:Literal[0,1,2]=0
    minutes:int|None=Field(default=None,ge=1,le=525600)

class Probe(BaseModel):
    model_config=ConfigDict(extra="forbid")
    dataset:str=Field(min_length=1,max_length=128)
    mode:Literal["full","lora"]
    fsdp:Literal[1,2]
    rounds:int=Field(default=3,ge=2,le=5)
    synthetic:bool
    confirmed:Literal[True]

def submit(c,kind,req,user):
    need(not any(t["status"] in ("running","queued") and t["kind"]=="train" for t in rows(c,"tasks",-1)),"训练运行中，暂缓 AutoConfig")
    need(not any(r["status"] in ("queued","running","cancelling") for r in rows(c,"autoconfig",-1)),"已有 AutoConfig 任务，请等待或取消")
    i=uid()
    item=put(c,"autoconfig",dict(id=i,status="queued",kind=kind,request=req,actor=user))
    queue(c,"autoconfig",i)
    event(c,f"AutoConfig {kind} {i}")
    return item

@router.post("/recommend")
def recommend(b:Options,request:Request):
    with db(True) as c:
        v=get(c,"versions",b.dataset)
        need(eligible(v) or v["kind"]=="history","此版本不可分析")
        return submit(c,"plan",b.model_dump(),request.state.user["id"])

@router.post("/probe")
def probe(b:Probe,request:Request):
    with db(True) as c:
        v=get(c,"versions",b.dataset)
        need(eligible(v) or (v['kind']=='history' and b.synthetic),"该版本不可用于压力测试")
        limits(b.mode,b.fsdp,not b.synthetic and v['kind']=='studio')
        args=dict(b.model_dump(),dataset="fixture1" if b.synthetic else b.dataset,context=b.dataset)
        return submit(c,"probe",args,request.state.user["id"])

@router.get("")
def history():
    with db() as c:
        return [{k:r[k] for k in ("id","created","status","kind","request","stage","error") if k in r} for r in rows(c,"autoconfig",60)]

@router.get("/intake")
def intake_summary():
    """Review status only. RAW episodes have no training loader indices."""
    with db() as c:
        c.execute("BEGIN")
        removed = {r["id"] for r in rows(c,"capture_queue",-1) if r.get("removed")}
        batches = [cap for cap in rows(c,"captures",-1)
                   if cap.get("source")=="mcap" and cap.get("purpose")=="unverified"
                   and cap["status"]=="ready" and cap["id"] not in removed]
        if not batches:
            return None
        reviews = {r["id"]:r["review"] for r in rows(c,"reviews",-1)}

    counts = Counter()
    tasks = Counter()
    issues = []
    for cap in batches:
        approved = []
        for episode in cap["episodes"]:
            key = f"{cap['id']}:{episode['index']}"
            review = reviews.get(key,{})
            status = review.get("status","pending")
            counts[status] += 1
            if status == "approved":
                tag = (review.get("tags") or ["未标注"])[0]
                tasks[tag] += 1
                approved.append((episode,tag))
        labels = Counter(tag for _,tag in approved)
        for episode,tag in approved:
            reasons = []
            gap = episode.get("stats",{}).get("singorix/wbcs/target",{}).get("max_gap_ms")
            if gap is None:
                reasons.append("缺少目标时间记录")
            elif gap > 100:
                reasons.append(f"控制目标间隔 {gap/1000:.3f} 秒")
            if episode.get("source_segment",{}).get("review_status") != "ok":
                reasons.append("采集端未判定")
            if len(approved) >= 10 and labels[tag] == 1 and max(labels.values()) >= .9*len(approved):
                reasons.append("本批仅此条使用该标签，请核对任务")
            if reasons:
                issues.append(dict(repo=cap["repo"], key=f"{cap['id']}:{episode['index']}",
                                   index=episode["index"], tag=tag, reasons=reasons))
    return dict(batches=len(batches),episodes=sum(counts.values()),counts=counts,tasks=tasks,issues=issues)


@router.get("/{i}")
def detail(i:str):
    with db() as c:return get(c,"autoconfig",i)

@router.post("/{i}/cancel")
def cancel(i:str):
    with db(True) as c:
        a=get(c,"autoconfig",i)
        need(a["status"] in ("queued","running"),"任务已结束或正在取消")
        if a['status']=='queued':
            for t in rows(c,"tasks",-1):
                if t["kind"]=="autoconfig" and t["ref"]==i and t["status"]=="queued":
                    put(c,"tasks",dict(t,status="cancelled",ended=now()))
                    return put(c,"autoconfig",dict(a,status="cancelled",ended=now()))
        return put(c,"autoconfig",dict(a,status="cancelling",stage="等待子进程退出"))
