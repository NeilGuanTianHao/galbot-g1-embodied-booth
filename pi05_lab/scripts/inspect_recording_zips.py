"""Ingest sealed robot-data-review packages. No extraction of user-supplied paths."""
import hashlib,json,os,shutil,stat,sys,tempfile,time,zipfile,re
from pathlib import Path

def entries(z):
    used=set()
    total=0
    for i,f in enumerate(z.infolist()):
        name=f.filename.rstrip("/")
        if i>4000 or not re.fullmatch(r"[\w-][\w.-]*(/[\w-][\w.-]*)*",name) or name.casefold() in used:
            raise ValueError("invalid member")
        used.add(name.casefold())
        total+=f.file_size
        if total>32*2**30 or f.file_size>max(1,f.compress_size)*120 or f.flag_bits&1 or stat.S_IFMT(f.external_attr>>16) not in (0,stat.S_IFDIR,stat.S_IFREG):
            raise ValueError("archive limit or type")
        if not f.is_dir():yield f

def copy(src,dst):
    h=hashlib.sha256()
    with src,dst.open("xb") as f:
        while b:=src.read(4*2**20):
            h.update(b);f.write(b)
    dst.chmod(0o440)
    return h.hexdigest()

def batch(z,folder):
    folder.mkdir()
    checks={}
    if sum(f.file_size for f in z.infolist())+48*2**30>shutil.disk_usage(folder).free:raise ValueError('insufficient reserve')
    for f in entries(z):
        if f.filename in ("meta.json","segments.json","segment_manifest.json") and f.file_size<=16*2**20: name=f.filename
        elif re.fullmatch("segments/seg_[0-9]+[.]mcap",f.filename) and f.file_size<=2**30: name=Path(f.filename).name
        else: raise ValueError(f.filename)
        checks[name]=copy(z.open(f),folder/name)
    m=json.loads((folder/"segment_manifest.json").read_text())
    if m["generator"]!="robot-data-review" or m["segment_count"]!=len(m["segments"]) or not m["segments"]:raise ValueError("manifest")
    names=[s["file"] for s in m["segments"]]
    if len(set(names))!=len(names) or set(names)!={"segments/"+k for k in checks if k.endswith(".mcap")}:raise ValueError("segment list")
    if not all(0<s["start_ns"]<s["end_ns"] for s in m["segments"]):raise ValueError("timestamps")
    (folder/"sha256.json").write_text(json.dumps(checks))
    print(folder.name,m["segment_count"],m.get("reviewed_count"),json.loads((folder/"meta.json").read_text()).get("precheck_report"),flush=True)

def ingest(p,base):
    if not p.is_file() or p.is_symlink() or not re.fullmatch(r"[\w-]+\.zip",p.name): raise ValueError("source")
    before=p.stat()
    if time.time()-before.st_mtime<30 or before.st_size>24*2**30 or shutil.disk_usage(base).free<48*2**30+before.st_size: raise ValueError("unstable file or capacity")
    with os.fdopen(os.open(p,os.O_RDONLY|os.O_NOFOLLOW),'rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    if (base/digest/'source.json').is_file():return digest
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        temp=Path(tmp)
        out=temp/"raw"
        out.mkdir()
        h=copy(os.fdopen(os.open(p,os.O_RDONLY|os.O_NOFOLLOW),"rb"),out/"original.zip")
        if h!=digest:raise ValueError("content changed")
        if (base/h).exists():
            print(p.name,"already ingested",h);return h
        with zipfile.ZipFile(out/"original.zip") as z:
            if "segment_manifest.json" in z.namelist():batch(z,out/p.stem)
            else:
                for i,f in enumerate(entries(z)):
                    if not f.filename.endswith(".zip") or i>20: raise ValueError(f.filename)
                    sub=temp/(str(i)+".zip")
                    if f.file_size+48*2**30>shutil.disk_usage(temp).free:raise ValueError('insufficient reserve')
                    copy(z.open(f),sub)
                    with zipfile.ZipFile(sub) as inner:batch(inner,out/(p.stem+"-"+str(i+1)))
        after=p.stat()
        if (before.st_mtime_ns,before.st_ino,before.st_size)!=(after.st_mtime_ns,after.st_ino,after.st_size):raise ValueError("changed source")
        (out/"source.json").write_text(json.dumps(dict(name=p.name,bytes=before.st_size,sha256=h)))
        for x in out.rglob("*"):x.chmod(0o550 if x.is_dir() else 0o440)
        out.rename(base/h)
        (base/h).chmod(0o550)
        print(p.name,h,flush=True)
        return h
if __name__=="__main__":
    os.umask(0o027)
    source,base=map(Path,sys.argv[1:])
    base.mkdir(exist_ok=True)
    for p in sorted(source.glob("*.zip")):ingest(p,base)
