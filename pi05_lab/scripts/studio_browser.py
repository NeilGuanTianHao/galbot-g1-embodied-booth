"""Local directory broker. No request ever supplies a filesystem path."""
import json
import os
from pathlib import Path
import queue
import re
import shutil
import socketserver
import sys
import threading
import time
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parent))
from ebp_snapshot import DB,ROOT,INBOX,SINCE,closed,digest,inventory,snapshot,internal_links

ROOTS={"ebp":ROOT,"manual":INBOX.parent/"imports"}
SOCK=Path("/run/pi05-browser/index.sock")
STATE=INBOX/".server-imports.json"
PENDING={"排队中","建立快照中"}
TEST={"fixture","test","calibration"}
RESERVE=64*2**30
jobs={}
mutex=threading.Lock()
work=queue.Queue()

def sources(base,depth=0):
    if base.is_symlink() or not base.is_dir() or base.resolve()!=base: return
    for d in sorted(base.iterdir()):
        if d.name.startswith((".","_")) or d.is_symlink() or not d.is_dir(): continue
        if not re.fullmatch(r"[\w-][\w. -]{0,159}",d.name): continue
        if (d/"meta").is_symlink(): continue
        if (d/"meta").is_dir():
            yield d
        elif depth<3:
            yield from sources(d,depth+1)

def describe(source,path,sessions,links=None):
    repo=path.relative_to(ROOTS[source]).as_posix()
    entry=dict(source=source,repo=repo,id=digest([source,repo]),purpose="history",reason="",bytes=0)
    try:
        old=source=="ebp" and (sessions.get(repo) or {}).get("started",0)<SINCE
        files=inventory(path,(internal_links(ROOT) if links is None else links) if old else None)
        if files["meta/info.json"][0]>2**20: raise ValueError()
        info=json.loads((path/"meta/info.json").read_text())
        latest=max(t[1] for t in files.values())/1e9
        version=str(info.get("codebase_version",""))[:16]
        fps=float(info.get("fps",0))
        if not 0<=fps<=240: raise ValueError()
        cams=[k for k,v in info.get("features",{}).items() if v.get("dtype")=="video"]
        entry.update(version=version,episodes=int(info.get("total_episodes",0)),frames=int(info.get("total_frames",0)),
                     fps=fps,cameras=len(cams),bytes=sum(t[0] for t in files.values()))
        session=sessions.get(repo) if source=="ebp" else None
        eligible=session and session["started"]>=SINCE
        test=repo.split("/")[0].lower() in TEST
        entry.update(purpose="test" if test else "capture" if eligible else "history")
        if not eligible:
            session=dict(repo=repo,session="manual-"+digest([source,repo]),started=session["started"] if session else latest,
                         reset=session["reset"] if session else "unknown",purpose="unverified" if source=="manual" and not test else entry["purpose"],source=source)
        key=digest([session,files])
        entry.update(id=key,modified=latest)
        if (INBOX/key/"snapshot.json").is_file(): entry["reason"]="已建立快照"
        elif version!="v3.0" or info.get("robot_type")!="galbot_g1": entry["reason"]="仅支持 G1 v3.0"
        elif min(entry["frames"],entry["episodes"])<=0: entry["reason"]="空录 · 无有效轨迹"
        elif source=="ebp" and repo in sessions and not sessions[repo]: entry["reason"]="采集中或未成功结束"
        elif time.time()-latest<30: entry["reason"]="等待文件稳定 30 秒"
        elif not fps or "meta/tasks.parquet" not in files or not all(any(f.startswith(p) for f in files) for p in
                ["data/","meta/episodes/","videos/"]+["videos/"+k+"/" for k in cams]) or not cams:
            entry["reason"]="缺少视频、索引或数据文件"
        if source=="manual" and entry["purpose"]=="history": entry["purpose"]="unverified"
        return entry,session
    except (OSError,ValueError,TypeError,KeyError,AttributeError,OverflowError,RecursionError):
        entry["reason"]="文件不可读、链接或元数据异常"
        return entry,None

def scan():
    sessions=closed(DB,True)
    links=internal_links(ROOT)
    items={}
    for source,base in ROOTS.items():
        for path in sources(base):
            row,session=describe(source,path,sessions,links)
            items[row["id"]]=(row,session)
    return items

def save():
    tmp=STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(jobs))
    tmp.replace(STATE)

def update(key,status):
    with mutex:
        jobs[key]["status"]=status
        save()

def consume():
    while True:
        key,source,session=work.get()
        try:
            update(key,"建立快照中")
            root=ROOTS[source]
            def unchanged():
                row,_=describe(source,root/session["repo"],closed(DB,True))
                return row["id"]==key and not row["reason"]
            if not unchanged(): raise ValueError("changed")
            result=snapshot(root,INBOX,session,unchanged,expected=key)
            status={"indexed":"已建立快照","copied":"已建立快照","capacity":"磁盘空间不足"}.get(result,"源目录变化，请刷新后重试")
        except Exception:
            traceback.print_exc()
            status="导入失败，检查源数据及权限后重试"
        update(key,status)
        work.task_done()

def handle(cmd):
    if cmd=={"op":"status"}:
        with mutex: return dict(jobs={k:dict(v) for k,v in jobs.items()})
    items=scan()
    with mutex:
        free=max(0,shutil.disk_usage(INBOX).free-RESERVE-sum(v["bytes"] for v in jobs.values() if v["status"] in PENDING))
        if cmd=={"op":"list"}:
            return dict(roots={k:str(p) for k,p in ROOTS.items()},free=free,items=[r for r,s in items.values()],
                        jobs={k:dict(v) for k,v in jobs.items()})
        ids=cmd.get("ids")
        if cmd.get("op")!="import" or not isinstance(ids,list) or not 1<=len(ids)<=20 or not all(isinstance(k,str) for k in ids):
            return dict(error="请选择 1 至 20 个目录")
        if len(set(ids))!=len(ids) or any(k not in items or items[k][0]["reason"] or jobs.get(k,{}).get("status") in PENDING for k in ids):
            return dict(error="目录发生变化、正在导入或已有快照，请刷新目录")
        if sum(items[k][0]["bytes"] for k in ids)>free: return dict(error="保留 64 GiB 后空间不足")
        for k in ids:
            row,session=items[k]
            jobs[k]=dict(repo=row["repo"],source=row["source"],status="排队中",bytes=row["bytes"],time=time.time())
        save()
        for k in ids: work.put((k,items[k][0]["source"],items[k][1]))
        return dict(accepted=ids)

class Request(socketserver.StreamRequestHandler):
    timeout=10
    def handle(self):
        try: response=handle(json.loads(self.rfile.readline(4096)))
        except Exception:
            traceback.print_exc()
            response={"error":"目录扫描失败，请检查采集服务与数据盘"}
        self.wfile.write(json.dumps(response).encode()+b"\n")

if __name__=="__main__":
    os.umask(0o027)
    if STATE.exists():
        jobs=json.loads(STATE.read_text())
        for key,v in jobs.items():
            if v["status"] in PENDING: v["status"]="已建立快照" if (INBOX/key).is_dir() else "导入已中断，请重试"
        save()
    threading.Thread(target=consume,daemon=True).start()
    SOCK.unlink(missing_ok=True)
    with socketserver.UnixStreamServer(str(SOCK),Request) as srv:
        SOCK.chmod(0o660)
        srv.serve_forever()
