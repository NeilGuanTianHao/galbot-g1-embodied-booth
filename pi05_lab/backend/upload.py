import hashlib, stat, tarfile, zipfile, os, shutil, re, json, uuid
from pathlib import Path,PurePosixPath
from backend.core import *
CHUNK=8*1024**2
G=1024**3
EXT=(".parquet",".json",".jsonl",".csv",".npz",".mp4",".jpg",".jpeg",".png",".txt",".md")
ARCH=(".zip",".tar.gz")
def valid(name,allow_archive=True):
    need(isinstance(name,str) and 0<len(name)<512 and not any(ch in name for ch in "\\:\0") and not any(ord(ch)<32 for ch in name),"非法路径")
    need(all(x not in ("",".","..") and len(x.encode())<=255 for x in name.split("/")),"非法路径")
    need(name.lower().endswith(EXT+(ARCH if allow_archive else ())),"文件类型未支持")
    return name

def create(c,data):
    files=data["files"]
    need(0<len(files)<=20000,"文件数量超限")
    need(len({valid(v["name"]).casefold() for v in files})==len(files),"重复路径")
    need(all(0<v["size"]<=100*G and re.fullmatch("[0-9a-f]{64}",v["sha256"]) for v in files),"文件大小或摘要不合法")
    size=sum(v["size"] for v in files)
    for old in rows(c,"uploads"):
        if old["status"]=="uploading" and old["files"]==files and old["name"]==data["name"]: return old
    reserved=sum(x["bytes"]-sum(x["offsets"]) for x in rows(c,"uploads") if x["status"]=="uploading")
    need(size<=100*G and shutil.disk_usage(D).free-reserved>size+16*G,"空间不足")
    i=uid()
    (D/"uploads"/i).mkdir()
    return put(c,"uploads",dict(id=i,name=data["name"],files=files,offsets=[0]*len(files),bytes=size,status="uploading"))

def append(c,i,idx,offset,buf):
    item=get(c,"uploads",i)
    need(item["status"]=="uploading" and 0<=idx<len(item["files"]),"上传已关闭")
    f=item["files"][idx]
    need(0<len(buf)<=CHUNK and offset==item["offsets"][idx] and offset+len(buf)<=f["size"],"分片位置不匹配")
    need(shutil.disk_usage(D).free>16*G+len(buf),"磁盘余量不足")
    p=D/"uploads"/i/str(idx)
    with p.open("r+b" if p.exists() else "xb") as out:
        need(out.seek(0,2)>=offset,"分片损坏")
        out.seek(offset)
        out.write(buf)
        out.truncate()
        out.flush()
        os.fsync(out.fileno())
    item["offsets"][idx]+=len(buf)
    put(c,"uploads",item)
    return {"offset":item["offsets"][idx]}

def verify_file(p,name):
    name=name.lower()
    with p.open("rb") as f: head=f.read(64)
    if name.endswith(".npz"):
        with zipfile.ZipFile(p) as z:
            need(0<len(z.filelist)<=256 and sum(i.file_size for i in z.filelist)<=min(p.stat().st_size*500,4*G),"NPZ 解压限制")
            for v in z.filelist:
                need(re.fullmatch(r"[\w. -]+\.npy",v.filename) and not v.flag_bits&1,"NPZ member")
    elif name.endswith(".mp4"): need(b"ftyp" in head,"MP4 签名无效")
    elif name.endswith(".parquet"): need(head[:4]==b"PAR1","Invalid parquet")
    elif name.endswith((".json",".jsonl",".csv",".txt",".md")):
        need(b"\x00" not in head,"Invalid text")
        if name.endswith(".json"):
            need(p.stat().st_size<64*1024*1024,"JSON 超限，请使用 JSONL")
            json.loads(p.read_text("utf-8-sig"))
    elif name.endswith((".jpg",".png",".jpeg")):
        from PIL import Image
        with Image.open(p) as img: img.verify()

def unpack(p,base,budget):
    iszip=zipfile.is_zipfile(p)
    with (zipfile.ZipFile(p) if iszip else tarfile.open(p,mode="r|gz")) as ar:
        for idx,entry in enumerate(ar.infolist() if iszip else ar):
            need(idx<30000,"归档文件过多")
            if iszip:
                kind=stat.S_IFMT(entry.external_attr>>16)
                need(kind in (0,stat.S_IFREG,stat.S_IFDIR) and not entry.flag_bits&1,"拒绝链接及加密文件")
                if entry.is_dir(): continue
                name,size=entry.filename,entry.file_size
            else:
                if entry.isdir(): continue
                need(entry.isfile() and not entry.issparse(),"拒绝非普通文件")
                name,size=entry.name,entry.size
            need(size>=0 and size<=budget[0],"归档超过解压配额")
            budget[0]-=size
            while name.startswith("./"): name=name[2:]
            dst=base/valid(name,False)
            dst.parent.mkdir(parents=True,exist_ok=True)
            with (ar.open(entry) if iszip else ar.extractfile(entry)) as src,dst.open("xb") as out:
                shutil.copyfileobj(src,out,1024**2)
            need(dst.stat().st_size==size,"解压校验失败")
            verify_file(dst,name)
            dst.chmod(0o440)

def publish(i):
    with db() as c: item=get(c,"uploads",i)
    src=D/"uploads"/i
    target=RAW/i
    target.mkdir()
    root=target/"content"
    root.mkdir()
    budget=[min(100*G,shutil.disk_usage(D).free-16*G,200*item["bytes"])]
    for j,f in enumerate(item["files"]):
        p=src/str(j)
        with p.open("rb") as stream:
            need(hashlib.file_digest(stream,"sha256").hexdigest()==f["sha256"],"SHA256 校验失败")
        p.chmod(0o440)
        name=f["name"]
        archive=name.lower().endswith(ARCH)
        dst=(target/"archives" if archive else root)/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        os.link(p,dst)
        if archive: unpack(p,root,budget)
        else: verify_file(dst,name)
    need(any(p.is_file() for p in root.rglob("*")),"空归档")
    write(target/"manifest.json",item["files"])
    (target/"manifest.json").chmod(0o440)
    for d in list(target.rglob("*"))+[target]:
        if d.is_dir(): d.chmod(0o550)
    with db(True) as c:
        item["status"]="published"
        put(c,"uploads",item)
        name=item["name"]
        key=hashlib.sha256(name.encode()).hexdigest()
        put(c,"datasets",dict(id=key,name=name))
        ver=1+sum(x["name"]==name for x in rows(c,"versions",100000))
        put(c,"versions",dict(id=i,name=name,dataset=key,version=ver,kind="upload",status="stored",bytes=item["bytes"]))
        event(c,"SHA256 verified "+i)
