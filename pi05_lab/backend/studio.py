"""Data Studio. Originals and frozen build inputs are never edited here."""
import hashlib
import socket
from fastapi import HTTPException
from typing import Literal
from fastapi import APIRouter,Request
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field,ConfigDict
from backend.core import *
from backend import mcap_rules as mcap
from backend.intake import INBOX
from backend.vocabulary import active as active_tags
from adapters.studio import FIELDS,PARTS,read_episode,safe

router=APIRouter(prefix="/studio")
class Input(BaseModel):
    model_config=ConfigDict(extra="forbid",str_strip_whitespace=True)
class Selection(Input):
    ids:list[str]=Field(min_length=1,max_length=20)

def broker(request,op,**args):
    if request.state.user["role"]!="admin": raise HTTPException(403,"仅管理员可以访问服务器目录")
    try:
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
            sock.settimeout(20)
            sock.connect("/run/pi05-browser/index.sock")
            sock.sendall(json.dumps(dict(op=op,**args)).encode()+b"\n")
            with sock.makefile("rb") as f: result=json.loads(f.readline(8*2**20))
    except (OSError,ValueError):
        raise HTTPException(503,"目录服务不可用，请检查 pi05-browser 和磁盘挂载")
    if "error" in result: raise HTTPException(409,result["error"])
    return result

@router.get("/directories")
def directories(request:Request):
    return broker(request,"list")

@router.get("/imports")
def imports(request:Request):
    return broker(request,"status")

@router.post("/imports",status_code=202)
def enqueue(b:Selection,request:Request):
    need(all(re.fullmatch("[a-f0-9]{64}",k) for k in b.ids),"目录标识无效")
    result=broker(request,"import",ids=b.ids)
    with db(True) as c: event(c,request.state.user["id"]+" · server import "+",".join(b.ids))
    return result

class Span(Input):
    start:int=Field(ge=0)
    end:int=Field(gt=0)
    task:str=Field(default="",max_length=300)
    tags:list[str]=Field(default_factory=list,max_length=40)
class Review(Input):
    status:Literal["pending","reviewing","approved","rejected","repair","uncertain"]="pending"
    result:Literal["unknown","success","failure","partial"]="unknown"
    grade:Literal["A","B","C"]="B"
    task:str=Field(default="",max_length=300)
    note:str=Field(default="",max_length=500)
    segments:list[Span]=Field(max_length=100)
    tags:list[str]=Field(default_factory=list,max_length=40)
    state:list[str]
    actions:list[str]
class Ref(Input):
    id:str
    rev:int
class Edit(Ref):
    review:Review
    tag_id:str=""
    tag_rev:int=0
class Edits(Input):
    items:list[Edit]=Field(min_length=1,max_length=500)
    reason:str=Field(min_length=1,max_length=200)
class Tag(Input):
    id:str=""
    rev:int=0
    name:str=Field(min_length=1,max_length=40)
    task:str=Field(min_length=1,max_length=300)
    state:list[str]
    actions:list[str]
    enabled:bool=True
class Spec(Input):
    format:Literal["ebp","mcap-left-position-v1"]="ebp"
    source_review_confirmed:bool=False
    name:str=Field(min_length=1,max_length=96)
    items:list[Ref]=Field(min_length=2,max_length=2000)
    views:dict[str,str]
    control:str=Field(min_length=2,max_length=240)
    frame:str=Field(min_length=2,max_length=120)
    units:str=Field(min_length=2,max_length=120)
    gripper:str=Field(min_length=2,max_length=240)
    sync:str=Field(min_length=2,max_length=240)
    source:str=Field(min_length=2,max_length=240)
    confirmed:bool

def resolve(c,key):
    snap,_,number=key.partition(":")
    need(re.fullmatch(r"[0-9a-f]{64}:(0|[1-9]\d{0,7})",key),"无效轨迹")
    cap=get(c,"captures",snap)
    need(cap["status"]=="ready" and int(number)<len(cap["episodes"]),"质检未完成")
    return cap,cap["episodes"][int(number)]

def current(c,key,e):
    doc=get(c,"reviews",key,True)
    if doc: return doc
    return dict(id=key,rev=0,review=Review(task=e["task"][:300],segments=[Span(start=0,end=max(1,e["length"]))],
                state=list(PARTS),actions=[x for x in PARTS if x not in e["locked"]]).model_dump())

def validate(e,r):
    for k in ("state","actions"):
        need(set(r[k])<=set(PARTS) and len(r[k])==len(set(r[k])),"未知或重复部位")
    need(not set(e["locked"]).intersection(r["actions"]),"锁定手臂不能参与动作监督")
    approved=r["status"]=="approved"
    if approved:
        need(not e["errors"],"存在阻断错误，禁止通过")
        need(r["result"]!="unknown" and r["tags"] and r["actions"] and r["segments"],"请填写结果、标签、动作部位和有效区间")
        need(r["grade"]!="C","C 级仅可隔离")
        need(not e["warnings"] or r["note"],"请在备注记录告警核查结果")
    last=0
    for seg in r["segments"]:
        need(last<=seg["start"]<seg["end"]<=e["length"],"片段须递增且不能重叠或越界")
        last=seg["end"]
        if approved:
            need(seg["end"]-seg["start"]>=50,"每段至少 50 帧")
            need(re.search(r"[a-zA-Z\u4e00-\u9fff]",seg["task"] or r["task"]),"请替换编号式指令")
    for t in r["tags"]+[t for seg in r["segments"] for t in seg["tags"]]:
        need(0<len(t.strip())<=40 and "," not in t and "，" not in t,"标签长度或分隔符不合法")

class Membership(Input):
    removed:bool
    revision:int=Field(ge=0)

@router.post("/captures/{key}/membership")
def membership(key:str,b:Membership,request:Request):
    actor=request.state.user
    if actor["role"]!="admin": raise HTTPException(403,"仅管理员可以移出或恢复批次")
    need(re.fullmatch("[0-9a-f]{64}",key),"无效批次")
    with db(True) as c:
        cap=get(c,"captures",key)
        old=get(c,"capture_queue",key,True) or {"removed":False,"revision":0}
        if old["revision"]!=b.revision or b.removed==old["removed"]:
            raise HTTPException(409,"批次状态已变更，刷新后再操作")
        action="移出审核" if b.removed else "恢复审核"
        event(c,f"{actor['id']} · {action} · {cap['repo']} · {key}")
        return put(c,"capture_queue",dict(id=key,removed=b.removed,revision=b.revision+1,
                                         actor=actor["id"],changed=now()))

def revcheck(c,item):
    cap,e=resolve(c,item.id)
    if (get(c,"capture_queue",cap["id"],True) or {}).get("removed"):
        raise HTTPException(409,"批次已移出审核，请先恢复该批次。当前编辑尚未保存。")
    cur=current(c,item.id,e)
    need(cur["rev"]==item.rev,"其他人已修改此轨迹，请刷新并核对")
    return cap,e,cur

@router.get("/catalog")
def catalog():
    with db() as c:
        c.execute("BEGIN")
        membership_by_id={r["id"]:r for r in rows(c,"capture_queue",-1)}
        caps,removed=[],[]
        for cap in rows(c,"captures",10000):
            membership=membership_by_id.get(cap["id"],{})
            cap["queue_rev"]=membership.get("revision",0)
            if membership.get("removed"):
                removed.append(dict(id=cap["id"],repo=cap["repo"],created=cap["created"],
                                    status=cap["status"],count=len(cap["episodes"]),queue_rev=cap["queue_rev"],
                                    changed=membership["changed"],actor=membership["actor"]))
                continue
            caps.append(cap)
            for e in cap["episodes"]:
                k=cap["id"]+":"+str(e["index"])
                e.update(current(c,k,e))
                if cap.get("source")=="mcap" and e["review"]["status"]=="approved":
                    e["publish_block"]=mcap.reason(cap,e,e["review"])
                    e["publish_check"]=e.get("source_segment",{}).get("review_status") is None
        builds=[{k:v for k,v in b.items() if k!="items"} for b in rows(c,"builds",500)]
        return dict(captures=caps,mcap=dict(format=mcap.FORMAT,fields=mcap.FIELDS,views=mcap.CAMERAS,sync=mcap.SYNC),
                    removed=sorted(removed,key=lambda x:-x["changed"]),tags=active_tags(c),parts=PARTS,fields=FIELDS,builds=builds,
                    scan=read(INBOX/"scan.json"),gates=read(P/"reports/studio-gates.json",{}))

@router.get("/episodes/{key}")
def episode(key:str):
    with db() as c:
        cap,e=resolve(c,key)
        hist=[json.loads(r[0]) for r in c.execute("select doc from revisions where json_extract(doc,'$.key')=? order by created desc",(key,))]
    if cap.get('source')=='mcap':return dict(series={},history=hist)
    try:
        import numpy as np
        t=read_episode(INBOX/cap["id"],e)
        a={k:np.asarray(t[k],float) for k in ("observation.state","action")}
        series={k:np.where(np.isfinite(v),v,None).tolist() for k,v in a.items()}
    except Exception: series={}
    return dict(series=series,history=hist)

@router.get("/media/{key}/{idx}")
def media(key:str,idx:int):
    with db() as c: cap,e=resolve(c,key)
    need(0<=idx<len(cap["cameras"]),"相机索引无效")
    v=e["videos"][cap["cameras"][idx]]
    base=INBOX.parent/"mcap-review" if cap.get("source")=="mcap" else INBOX
    return FileResponse(safe(base/cap["id"],v["file"]),media_type="video/mp4",headers={"Cache-Control":"private, max-age=600"})

@router.post("/tags")
def tag(b:Tag,request:Request):
    with db(True) as c:
        need(not re.search("[，,]",b.name),"标签不可带逗号")
        old=get(c,"tags",b.id) if b.id else None
        need(old and old["enabled"] and b.rev==old["rev"] if b.id else b.enabled and b.rev==0,"标签已变更，请刷新")
        need(not any(t["name"].casefold()==b.name.casefold() and t["id"]!=b.id for t in active_tags(c)),"标签名称重复")
        for parts in (b.actions,b.state):
            need(parts and set(parts)<=set(PARTS) and len(set(parts))==len(parts),"State 和动作各至少选择一个有效部位")
        need(re.search("[a-zA-Z\\u4e00-\\u9fff]",b.task),"请提供有效指令")
        item={**(old or {}),**b.model_dump(),"category":"G1","rev":b.rev+1,"id":b.id or uid()}
        if not b.enabled: item=dict(old,rev=b.rev+1,enabled=False)
        event(c,request.state.user["id"]+" · "+("save" if b.enabled else "retire")+" tag "+item["name"])
        return put(c,"tags",item)

@router.post("/reviews")
def edit(b:Edits,request:Request):
    actor=request.state.user["id"]
    with db(True) as c:
        result=[]
        tags={t["name"]:t for t in active_tags(c)}
        for item in b.items:
            cap,e,cur=revcheck(c,item)
            r=item.review.model_dump()
            if item.tag_id or r["status"]=="approved":
                need(len(r["tags"])==1 and r["tags"][0] in tags,"请选择一个有效标签")
                tag=tags[r["tags"][0]]
                need((item.tag_id,item.tag_rev)==(tag["id"],tag["rev"]),"标签已修改，请刷新后重新选择")
                r["state"]=tag["state"]
                r["actions"]=[p for p in tag["actions"] if p not in e["locked"]]
                if r["status"]=="approved":
                    need(r["actions"]==tag["actions"],"标签与锁臂冲突，无法通过")
                    if r["result"]=="unknown": r["result"]="success"
                    if not re.search(r"[a-zA-Z\u4e00-\u9fff]",r["task"]): r["task"]=tag["task"]
            if r["status"] in ("uncertain","rejected"): need(r["note"],"请简述原因")
            validate(e,r)
            rec=dict(tag_id=item.tag_id,tag_rev=item.tag_rev,author=actor,rev=item.rev+1,review=r,modified=now(),reason=b.reason)
            put(c,"revisions",dict(id=uid(),key=item.id,**rec))
            result.append(put(c,"reviews",dict(id=item.id,**rec)))
        event(c,f"{actor} · review {len(result)} · {b.reason}")
        return result

def axes(r):
    return {k:sorted(i for part in r[k] for i in PARTS[part]) for k in ("state","actions")}

@router.post("/builds")
def build(b:Spec,request:Request):
    need(b.confirmed,"仅限新采集并已核实语义的数据")
    views=b.views
    need(views.get("base") and set(views)<={"base","left","right"} and len(set(views.values()))==len(views),"相机映射有误")
    recording=b.format==mcap.FORMAT
    if recording:
        need(all(mcap.CAMERAS.get(k)==v for k,v in views.items()),"MCAP 相机映射错误")
        need(b.sync==mcap.SYNC,"同步规则已更新，请刷新后重新确认")
        for field in (b.control,b.frame,b.units,b.gripper,b.source):
            need(field.lower() not in {"未知","待确认","未确认","不确定","待核实","unknown","tbd","n/a","暂无"},"请核实并填写控制定义与来源")
    else:
        for k,cam in views.items():
            for word,side in (("left","left"),("right","right"),("head","base"),("chest","base")):
                if word in cam.lower(): need(k==side,"相机角色冲突")
    contract=b.model_dump(exclude={"name","items"} if recording else {"name","items","format","source_review_confirmed"})
    fields=mcap.FIELDS if recording else FIELDS
    mask_for=mcap.mask if recording else axes
    items=[]
    seen=set()
    with db(True) as c:
        for ref in b.items:
            cap,e,doc=revcheck(c,ref)
            r=doc["review"]
            if recording:
                problem=mcap.reason(cap,e,r)
                need(not problem,problem)
                need(e["source_segment"].get("review_status")=="ok" or b.source_review_confirmed,
                     "采集端缺少审核标记，请逐段复核并确认")
            else:
                need(cap.get("purpose","capture")=="capture" and cap.get("source","ebp")=="ebp","历史或来源未核实的批次仅限审核")
            need(r["status"]=="approved","仅允许审核通过的轨迹")
            validate(e,r)
            need(cap["session"]!="fixture" and cap["repo"].split("/")[0].lower() not in ("fixture","test","calibration"),"测试或标定批次禁止正式发布")
            origin=cap["session"]+":"+str(e["source_segment"]["index"] if recording else e["index"])
            need(origin not in seen,"同一源轨迹不可重复选择")
            seen.add(origin)
            need(set(views.values())<=set(e["videos"]),"缺失映射相机")
            if not items: fps=cap["fps"]; mask=mask_for(r)
            need(cap["fps"]==fps and mask==mask_for(r),"同一版本必须使用一致的频率与部位配置")
            items.append(dict(snapshot=cap["id"],repo=cap["repo"],session=cap["session"],origin=origin,episode=e,**doc))
            if recording: items[-1]["raw_sha256"]=cap["raw_sha256"]
        contract.update(axes=mask,state_names=fields,action_names=fields,policy="masked-flow-v1",
                        runtime="Only use the listed action axes. No implicit zero commands for excluded axes.")
        i=uid()
        version=1+c.execute("select count(*) from versions where json_extract(doc,'$.name')=?",(b.name,)).fetchone()[0]
        plan=dict(id=i,name=b.name,version=version,fps=fps,items=items,contract=contract,status="queued",publisher=request.state.user["id"])
        put(c,"builds",plan)
        put(c,"datasets",dict(id=i,name=b.name))
        put(c,"versions",dict(id=i,name=b.name,version=version,status="converting",kind="studio",bytes=0))
        queue(c,"studio",i)
        event(c,f"{plan['publisher']} · publish {i} · {len(items)} episodes")
        return dict(id=i,version=version)

@router.get("/builds/{i}")
def manifest(i:str):
    with db() as c: return get(c,"builds",i)
