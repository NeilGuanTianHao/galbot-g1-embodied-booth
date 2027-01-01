"""LAB operator confirmation for a locally commissioned task host. No low-level motion API."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import stat
import struct
from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from backend import g1_models as g1
from backend.core import D, db, event, motion_busy, need, now, read, shadow_busy, uid

router=APIRouter(prefix="/runtime/tasks")
SOCK=Path("/run/pi05-g1-control/task.sock")
FINAL={"completed","stopped","failed_stopped","rejected"}
STATES=FINAL|{"accepted","running","stopping"}


class Choice(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    model:str=Field(max_length=60)
    target:str=Field(max_length=30)


class Confirmation(Choice):
    token:str=Field(min_length=42,max_length=48)


def actor(req):
    if req.state.user["role"]!="admin":
        raise HTTPException(403,"真机执行需要管理员权限")
    if req.method=="POST" and req.headers.get("origin") not in (
            "http://localhost:7860","http://127.0.0.1:7860"):
        raise HTTPException(403,"请在本机 LAB 界面确认")
    return req.state.user["id"]


def exchange(action,**fields):
    """Only trust the site adapter under a root-managed directory. Never retry dispatch."""
    try:
        parent=SOCK.parent.lstat()
        s=SOCK.lstat()
        need(stat.S_ISDIR(parent.st_mode) and parent.st_uid==0 and not parent.st_mode&0o022
             and stat.S_ISSOCK(s.st_mode) and not s.st_mode&0o007,"控制端权限异常")
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as conn:
            conn.settimeout(.8)
            conn.connect(str(SOCK))
            _,peer,_=struct.unpack("3i",conn.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
            need(peer==s.st_uid and peer!=os.getuid(),"控制端身份不符")
            rid=uid()
            payload=dict(version=1,action=action,request_id=rid,**fields)
            conn.sendall(json.dumps(payload,allow_nan=False).encode()+b"\n")
            with conn.makefile("rb") as f:
                line=f.readline(16385)
            need(len(line)<=16384 and line.endswith(b"\n"),"控制端响应不完整")
            data=json.loads(line)
            need(isinstance(data,dict) and data.get("request_id")==rid and data.get("version")==1,
                 "控制端响应不匹配")
            return data
    except FileNotFoundError as exc:
        raise ValueError("尚未接入现场动作服务。当前可使用只读测试。") from exc
    except (OSError,TypeError,json.JSONDecodeError,UnicodeError) as exc:
        raise ValueError("现场动作服务连接异常，未确认执行状态") from exc


def ready(item):
    data=exchange("preflight",task=item)
    need(data.get("task")==item and data.get("ready") is True
         and all(data.get(k) is True for k in ("exclusive","watchdog","calibrated","scene_checked","stop_ready")),
         "当前模型或场景未获现场控制端放行")
    result={k:data.get(k) for k in ("device","epoch")}
    need(all(isinstance(v,str) and 0<len(v)<=96 for v in result.values()),"设备或授权版本缺失")
    return result


def check_idle(c):
    need(not shadow_busy(c),"已有运行中或状态待确认的会话")
    need(not c.execute("SELECT 1 FROM tasks WHERE json_extract(doc,'$.kind') IN ('train','autoconfig') "
                       "AND json_extract(doc,'$.status') IN ('running','queued') LIMIT 1").fetchone(),"训练资源使用中")
    need(read(D/"runtime/bridge.json",{}).get("busy") is False,"采集服务忙或未连接")


def take(c,i):
    row=c.execute("SELECT doc FROM g1_runs WHERE id=?",(i,)).fetchone()
    need(row,"任务不存在")
    return json.loads(row[0])


def update(i,action):
    with db() as c:
        r=take(c,i)
    if r["status"] in FINAL:return r
    try:
        data=exchange(action,run_id=i,task=r["task"],binding=r["binding"],
                      operator=r["operator"],start_before=r["start_before"])
        state=data.get("status")
        need(data.get("run_id")==i and state in STATES and data.get("binding")==r["binding"],
             "任务回执不匹配")
        need(state not in FINAL or data.get("standstill") is True,"停止未确认")
        need(state!="rejected" or data.get("never_started") is True,"拒绝原因未确认")
    except (ValueError,TypeError):
        state="unknown"
    with db(True) as c:
        latest=take(c,i)
        if latest["status"] in FINAL:return latest
        if latest["status"]=="stopping" and state in ("running","accepted"):state="stopping"
        if latest["status"]=="running" and state=="accepted":state="running"
        if latest["status"]!=state:
            latest.update(status=state,updated=now())
            c.execute("UPDATE g1_runs SET doc=? WHERE id=?",(json.dumps(latest),i))
            event(c,f"G1 {i} {state}")
        return latest


@router.get("/catalog")
def catalog():
    with db() as c:
        items=[]
        for key in g1.KNOWN:
            try:items.append(g1.model(c,key))
            except (ValueError,KeyError,OSError):continue
        busy=motion_busy(c)
        history=[json.loads(r[0]) for r in c.execute("SELECT doc FROM g1_runs ORDER BY created DESC LIMIT 8")]
    return dict(models=items,active=busy[0] if busy else None,history=history)


@router.get("/check")
def preflight(model:str,target:str,request:Request):
    with db() as c:
        item=g1.selection(c,model,target)
    try:
        actor(request)
        with db() as c:check_idle(c)
        return dict(ready=True,**ready(item))
    except (ValueError,HTTPException) as e:
        return dict(ready=False,reason=getattr(e,"detail",str(e)))


@router.post("/prepare")
def prepare(b:Choice,request:Request):
    user=actor(request)
    with db() as c:
        check_idle(c)
        item=g1.selection(c,b.model,b.target)
    binding=ready(item)
    token=secrets.token_urlsafe(32)
    expiry=now()+20
    with db(True) as c:
        check_idle(c)
        c.execute("DELETE FROM g1_confirm WHERE expires<=? OR actor=?",(now(),user))
        c.execute("INSERT INTO g1_confirm VALUES(?,?,?,?)",(hashlib.sha256(token.encode()).hexdigest(),
                  expiry,user,json.dumps([item,binding])))
    return dict(task=item,token=token,device=binding["device"],expires=expiry)


@router.post("/confirm")
def confirm(b:Confirmation,request:Request):
    user=actor(request)
    key=hashlib.sha256(b.token.encode()).hexdigest()
    with db(True) as c:
        row=c.execute("SELECT expires,binding FROM g1_confirm WHERE id=? AND actor=?",(key,user)).fetchone()
        need(row,"确认已使用或失效")
        c.execute("DELETE FROM g1_confirm WHERE id=?",(key,))
    item,binding=json.loads(row[1])
    need(now()<row[0] and item["model"]==b.model and item["target"]==b.target,"确认过期或选择已变更")
    need(ready(item)==binding,"现场授权已变更")
    with db(True) as c:
        check_idle(c)
        need(now()<row[0] and g1.selection(c,b.model,b.target)==item,"配置已变更，请重新核对")
        i=uid()
        r=dict(id=i,status="dispatching",task=item,binding=binding,operator=user,created=now(),
               start_before=min(row[0],now()+2))
        c.execute("INSERT INTO g1_runs VALUES (?,?,?)",(i,r["created"],json.dumps(r)))
        c.execute("DELETE FROM g1_confirm")
        event(c,f"G1 {user} {i} {b.model} {b.target} confirmed")
    return update(i,"start")


@router.get("/runs/{i}")
def status(i:str):
    return update(i,"status")


@router.post("/runs/{i}/stop")
def stop(i:str,request:Request):
    actor(request)
    return update(i,"stop")
