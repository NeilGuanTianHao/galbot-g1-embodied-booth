"""Local only. All paths in manifests must stay inside the immutable version."""
import csv, io, json, re, subprocess
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

def safe(root,relative):
    p=(root/relative).resolve()
    if not p.is_relative_to(root.resolve()) or not p.is_file(): raise ValueError("Invalid source path")
    return p

def rgb(frame):
    if isinstance(frame,dict): frame=Image.open(io.BytesIO(frame["bytes"])).convert("RGB")
    if not isinstance(frame,Image.Image):
        if frame.dtype!=np.uint8 or frame.ndim!=3 or frame.shape[-1]!=3: raise ValueError("Expected uint8 HWC RGB")
        frame=Image.fromarray(frame)
    frame.thumbnail((224,224))
    padded=Image.new("RGB",(224,224))
    padded.paste(frame,((224-frame.width)//2,(224-frame.height)//2))
    return np.asarray(padded)

def video(path,offset,n,fps):
    cmd=["ffmpeg","-nostdin","-v","error","-xerror","-threads","2","-protocol_whitelist","file","-f","mov","-ss",str(offset),"-i",str(path),
         "-map","0:v:0","-frames:v",str(n),"-vf","scale=224:224:force_original_aspect_ratio=decrease,pad=224:224:(ow-iw)/2:(oh-ih)/2",
         "-fps_mode","passthrough","-pix_fmt","rgb24","-f","rawvideo","pipe:1"]
    probe=subprocess.check_output(["ffprobe","-v","error","-protocol_whitelist","file","-f","mov","-select_streams","v:0","-show_entries","stream=avg_frame_rate,duration","-of","json",str(path)],timeout=30)
    s=json.loads(probe)["streams"][0]
    a,b=map(float,s["avg_frame_rate"].split("/"))
    if abs(a/b-fps)>.01 or float(s["duration"])+.5/fps<offset+n/fps: raise ValueError("Camera FPS or time range mismatch")
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        try:
            for _ in range(n):
                buf=proc.stdout.read(224*224*3)
                if len(buf)!=224*224*3: raise ValueError("Missing video frame")
                yield np.frombuffer(buf,np.uint8).reshape(224,224,3)
            if proc.wait(timeout=20): raise ValueError("Video decoding error")
        finally:
            if proc.poll() is None: proc.terminate()

def names(info,key):
    f=info["features"][key]
    fields=f.get("names")
    if isinstance(fields,dict): fields=next(iter(fields.values()))
    return fields or []

def load(root,limit=0):
    metas=list(root.rglob("meta/info.json"))
    if not metas:
        paths=list(root.rglob("g1.json"))
        if len(paths)!=1: raise ValueError("Files stored. Provide one g1.json or LeRobot meta/info.json for conversion.")
        info=json.loads(paths[0].read_text())
        return info,generic(paths[0].parent,info)
    if len(metas)!=1: raise ValueError("Choose a single LeRobot dataset")
    root=metas[0].parents[1]
    info=json.loads(metas[0].read_text())
    cameras=[k for k,v in info["features"].items() if v["dtype"] in ("video","image")]
    if any(not re.fullmatch(r"[\w. -]+",k) for k in cameras): raise ValueError("Camera key")
    meta=dict(fps=info["fps"],state_names=names(info,"observation.state"),action_names=names(info,"action"),source=info["codebase_version"],robot=info.get("robot_type"))
    return meta,lerobot(root,info,cameras,limit)

def lerobot(root,info,cameras,limit):
    v3=info["codebase_version"]=="v3.0"
    if not v3 and info["codebase_version"]!="v2.1": raise ValueError("LeRobot v2.1 or v3.0 required")
    if v3:
        eps=[e for f in sorted(root.glob("meta/episodes/*/*.parquet")) for e in pq.read_table(f).to_pylist()]
        tasks={int(t["task_index"]):t.get("__index_level_0__",t.get("task")) for t in pq.read_table(root/"meta/tasks.parquet").to_pylist()}
    else:
        eps=[json.loads(l) for l in (root/"meta/episodes.jsonl").read_text().splitlines()]
        tasks={t["task_index"]:t["task"] for t in map(json.loads,(root/"meta/tasks.jsonl").read_text().splitlines())}
    if len(eps)!=info["total_episodes"] or sum(e["length"] for e in eps)!=info["total_frames"]: raise ValueError("Incomplete episodes")
    for ep in eps[:limit or None]:
        i=int(ep["episode_index"])
        c,f=(int(ep["data/chunk_index"]),int(ep["data/file_index"])) if v3 else (i//info["chunks_size"],i)
        basename=f"file-{f:03}" if v3 else f"episode_{i:06}"
        table=pq.read_table(root/f"data/chunk-{c:03}/{basename}.parquet",filters=[("episode_index","=",i)]).to_pydict()
        n=ep["length"]
        if table["frame_index"]!=list(range(n)): raise ValueError("Episode indices do not match")
        images={}
        for k in cameras:
            if info["features"][k]["dtype"]=="image":
                images[k]=map(rgb,table[k])
            elif v3:
                v="videos/"+k+"/"
                start=ep[v+"from_timestamp"]
                if abs((ep[v+"to_timestamp"]-start)*info["fps"]-n)>.51: raise ValueError("Video time alignment")
                path=f"{v}chunk-{int(ep[v+'chunk_index']):03}/file-{int(ep[v+'file_index']):03}.mp4"
                images[k]=video(safe(root,path),start,n,info["fps"])
            else:
                images[k]=video(safe(root,f"videos/chunk-{c:03}/{k}/{basename}.mp4"),0,n,info["fps"])
        yield dict(id=str(i),success=ep.get("success"),batch=ep.get("batch"),state=table["observation.state"],actions=table["action"],time=table["timestamp"],tasks=[tasks[t] for t in table["task_index"]],images=images)

def generic(root,info):
    for e in info["episodes"]:
        src=safe(root,e["file"])
        images={}
        clocks=dict(e.get("timestamps",{}))
        if src.suffix==".npz":
            with np.load(src,allow_pickle=False) as z:
                s,a,t=z["state"],z["actions"],z["timestamp"]
                for alias in z.files:
                    if alias.startswith("clock_"): clocks[alias[6:]]=z[alias]
                for k in info["views"].values():
                    if k in z:
                        frames=z[k]
                        if len(frames)!=len(s): raise ValueError("Camera length")
                        images[k]=map(rgb,frames)
        else:
            with src.open() as f:
                if src.suffix==".csv": rows=[dict(r,state=json.loads(r["state"]),actions=json.loads(r["actions"])) for r in csv.DictReader(f)]
                elif src.suffix==".jsonl": rows=list(map(json.loads,f))
                else: rows=json.load(f)
            s,a,t=([r[k] for r in rows] for k in ("state","actions","timestamp"))
        for k,file in e.get("videos",{}).items():
            offset=e.get("offsets",{}).get(k,0)
            if not np.isfinite(offset) or offset<0 or k in images: raise ValueError("Invalid offset or duplicate camera")
            images[k]=video(safe(root,file),offset,len(s),info["fps"])
        yield dict(id=str(e["id"]),clocks=clocks,batch=e.get("batch"),success=e.get("success"),state=s,actions=a,time=t,tasks=[e["task"]]*len(s),images=images)
