"""Standalone EBP reader. Never follows dataset links or accepts paths from LAB."""
import datetime as dt
import hashlib
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import tempfile
import time

DB=Path("/var/lib/ebp/server/ebp-server.sqlite3")
ROOT=Path("/data/ebp/datasets")
INBOX=Path("/data2/pi05-g1/data-studio/inbox")
SINCE=dt.datetime.fromisoformat("2026-12-17T00:00:00+08:00").timestamp()
ALLOW=r"meta/(?:info\.json|tasks\.parquet|episodes/chunk-\d+/file-\d+\.parquet)|data/chunk-\d+/file-\d+\.parquet|videos/[\w. -]+/chunk-\d+/file-\d+\.mp4"

def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()

def closed(db, include_history=False):
    latest={}
    wal=Path(str(db)+"-wal")
    stable=not wal.exists()
    before=db.stat().st_mtime_ns
    uri=db.as_uri()+"?mode=ro"+("&immutable=1" if stable else "")
    with sqlite3.connect(uri,uri=True,timeout=2) as c:
        c.row_factory=sqlite3.Row
        c.execute("pragma query_only=ON")
        for r in c.execute("select * from sessions where kind='recording' order by created_at desc"):
            m=json.loads(r["metadata"])
            repo=m.get("dataset")
            if not isinstance(repo,str) or not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*",repo): continue
            if repo in latest: continue
            latest[repo]=None
            if r["status"]!="succeeded" or not r["finished_at"]: continue
            when=r["started_at"] or r["created_at"]
            try: ts=float(when)
            except ValueError: ts=dt.datetime.fromisoformat(when.replace("Z","+00:00")).timestamp()
            if ts<SINCE and not include_history: continue
            # Only whitelisted values leave this process.
            params=" ".join(str(r[k]) for k in r.keys() if k not in ("metadata","session_output"))
            reset=re.search(r"reset_pose[=\s]+([\w.-]+)",params)
            latest[repo]=dict(repo=repo,session=str(r["id"]),started=ts,finished=str(r["finished_at"]),
                              reset=reset[1] if reset else "unknown")
    if stable and (wal.exists() or before!=db.stat().st_mtime_ns): raise ValueError("EBP changed during inspection")
    if include_history: return latest
    return [v for v in latest.values() if v]

def internal_links(base):
    # Only count links inside actual G1 dataset layout, never symlinks.
    counts={}
    for folder,dirs,files in os.walk(base,followlinks=False):
        d=Path(folder)
        for name in files:
            if not name.endswith((".mp4",".json",".parquet")): continue
            p=d/name
            try: st=p.lstat()
            except FileNotFoundError: continue
            if st.st_nlink<=1 or not stat.S_ISREG(st.st_mode): continue
            if not any(re.fullmatch(ALLOW,"/".join(p.relative_to(base).parts[-n:])) for n in (2,3,4)): continue
            key=(st.st_dev,st.st_ino)
            counts[key]=counts.get(key,0)+1
    return counts

def regular(st,links):
    return stat.S_ISREG(st.st_mode) and (st.st_nlink==1 or (links or {}).get((st.st_dev,st.st_ino))==st.st_nlink)

def inventory(root,links=None):
    result={}
    for p in sorted(root.rglob("*")):
        if p.is_symlink(): raise ValueError("source symlink")
        rel=p.relative_to(root).as_posix()
        if not re.fullmatch(ALLOW,rel): continue
        st=p.stat()
        if not regular(st,links): raise ValueError("source not private regular file")
        result[rel]=(st.st_size,st.st_mtime_ns,st.st_ino)
    if "meta/info.json" not in result: raise ValueError("missing info")
    return result

def snapshot(root,inbox,session,still_closed,expected=None):
    # Manual and timed imports share capacity and deduplication checks.
    with (inbox/".writer.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _snapshot(root,inbox,session,still_closed,expected)

def _snapshot(root,inbox,session,still_closed,expected):
    if ".." in Path(session["repo"]).parts or Path(session["repo"]).is_absolute(): raise ValueError("invalid dataset")
    src=root/session["repo"]
    if src.resolve()!=src.absolute() or not src.is_dir(): raise ValueError("missing or indirect path")
    shared=root==ROOT and session.get("purpose") in ("test","history")
    links=internal_links(root) if shared else None
    files=inventory(src,links)
    if expected and expected!=digest([session,files]): raise ValueError("capture changed")
    if max(x[1] for x in files.values())>time.time_ns()-30_000_000_000: return "settling"
    if files["meta/info.json"][0]>2**20: raise ValueError("oversized metadata")
    info=json.loads((src/"meta/info.json").read_text())
    if info.get("robot_type")!="galbot_g1" or info["codebase_version"]!="v3.0": return "unsupported"
    if not info["total_frames"] or not info["total_episodes"]: return "empty"
    key=digest([session,files])
    if (inbox/key).exists(): return "indexed"
    size=sum(x[0] for x in files.values())
    if shutil.disk_usage(inbox).free < size+64*2**30: return "capacity"
    with tempfile.TemporaryDirectory(dir=inbox,prefix=".import-") as tmp:
        stage=Path(tmp)/"data"
        stage.mkdir(mode=0o750)
        sha={}
        for rel,(n,_,_) in files.items():
            dest=stage/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            h=hashlib.sha256()
            with os.fdopen(os.open(src/rel,os.O_RDONLY|getattr(os,"O_NOFOLLOW",0)),"rb") as f,dest.open("xb") as o:
                st=os.fstat(f.fileno())
                if not regular(st,links) or (st.st_size,st.st_mtime_ns,st.st_ino)!=files[rel]: raise ValueError("file changed")
                while buf:=f.read(2**20):
                    if o.tell()+len(buf)>n: raise ValueError("file changed")
                    h.update(buf)
                    o.write(buf)
                if o.tell()!=n: raise ValueError("file changed")
            sha[rel]=h.hexdigest()
        if files!=inventory(src,internal_links(root) if shared else None) or not still_closed(): raise ValueError("capture changed")
        (stage/"snapshot.json").write_text(json.dumps(dict(**session,id=key,bytes=size,sha=sha,created=time.time())))
        for p in stage.rglob("*"): p.chmod(0o550 if p.is_dir() else 0o440)
        stage.rename(inbox/key)
        (inbox/key).chmod(0o550)
    return "copied"

def main():
    os.umask(0o027)
    statuses=[]
    for s in closed(DB):
        try: result=snapshot(ROOT,INBOX,s,lambda:s in closed(DB))
        except Exception as e: result=str(e)[:180]
        statuses.append(dict(**s,status=result))
    tmp=INBOX/".scan.tmp"
    tmp.write_text(json.dumps(dict(time=time.time(),items=statuses)))
    tmp.replace(INBOX/"scan.json")

if __name__=="__main__": main()
