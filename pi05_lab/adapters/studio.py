"""CPU inspection of closed Galbot EBP v3 snapshots and reviewed spans."""
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from adapters.sources import safe, names, video

PARTS={"left_arm":list(range(7)),"right_arm":list(range(7,14)),"left_gripper":[14],"right_gripper":[15]}
FIELDS=[side+"_arm.ee_pose."+a for side in ("left","right") for a in ("x","y","z","qx","qy","qz","qw")]+["left_gripper.trigger","right_gripper.trigger"]

def verify(root):
    m=json.loads((root/"snapshot.json").read_text())
    if root.name!=m["id"]: raise ValueError("snapshot id")
    for rel,expected in m["sha"].items():
        with safe(root,rel).open("rb") as f:
            h=hashlib.sha256()
            while b:=f.read(2**20): h.update(b)
            if h.hexdigest()!=expected: raise ValueError("SHA256 "+rel)
    return m

def read_episode(root,row):
    t=pq.read_table(safe(root,row["data"]),filters=[("episode_index","=",row["index"])])
    return t.to_pydict()

def check_video(path,fps,motion=None):
    import av
    with av.open(str(path),format="mov",options={"protocol_whitelist":"file"}) as f:
        stream=f.streams.video[0]
        stream.thread_count=2
        if abs(float(stream.average_rate)-fps)>.01: raise ValueError("FPS")
        count=0
        last=None
        for frame in f.decode(stream):
            if frame.is_corrupt or frame.pts is None or abs(float(frame.time)*fps-count)>.51:
                raise ValueError("解码或 PTS 不连续")
            if motion is not None:
                from adapters.camera_timing import thumbnail
                image=thumbnail(frame)
                motion.append(0.0 if last is None else float(np.mean(np.abs(image.astype(np.int16)-last))))
                last=image
            count+=1
        return count

def estimate_timing(row,state,fps,motion):
    from adapters.camera_timing import estimate
    signals={}
    for k,v in row["videos"].items():
        a=round(v["start"]*fps)
        signals[k]=motion[v["file"]][a:a+row["length"]]
    return estimate(state,signals,fps)

def inspect(root):
    m=verify(root)
    info=json.loads(safe(root,"meta/info.json").read_text())
    fps=info["fps"]
    if not 0<fps<=240 or info["robot_type"]!="galbot_g1" or info["codebase_version"]!="v3.0": raise ValueError("G1 v3.0 / fps")
    if any(names(info,k)!=FIELDS for k in ("action","observation.state")): raise ValueError("未知 State / Action 字段顺序，需独立适配")
    cams=[k for k,v in info["features"].items() if v["dtype"]=="video"]
    if not cams or any(not re.fullmatch(r"[\w. -]+",k) for k in cams): raise ValueError("相机配置缺失")
    tasks={int(t["task_index"]):t.get("__index_level_0__",t.get("task")) for t in pq.read_table(safe(root,"meta/tasks.parquet")).to_pylist()}
    eps=[e for f in sorted(m["sha"]) if f.startswith("meta/episodes/") for e in pq.read_table(safe(root,f)).to_pylist()]
    eps.sort(key=lambda e:e["episode_index"])
    if not eps or [e["episode_index"] for e in eps]!=list(range(info["total_episodes"])) or sum(e["length"] for e in eps)!=info["total_frames"]: raise ValueError("不完整的 Episode 索引")
    counts={}
    motion={}
    results=[]
    for e in eps:
        idx,n=int(e["episode_index"]),int(e["length"])
        err,warn,locked=[],[],[]
        row=dict(index=idx,length=n,task="",errors=err,warnings=warn,locked=locked,videos={},
                 data=f"data/chunk-{int(e['data/chunk_index']):03}/file-{int(e['data/file_index']):03}.parquet")
        results.append(row)
        for k in cams:
            v="videos/"+k+"/"
            try:
                start=float(e[v+"from_timestamp"])
                end=float(e[v+"to_timestamp"])
                rel=f"{v}chunk-{int(e[v+'chunk_index']):03}/file-{int(e[v+'file_index']):03}.mp4"
                if rel not in counts:
                    try: counts[rel]=check_video(safe(root,rel),fps,motion.setdefault(rel,[]) if len(cams)==3 else None)
                    except Exception as exc: counts[rel]=str(exc)
                count=counts[rel]
                if not isinstance(count,int): raise ValueError(count)
                if not 0<=start<end or abs(start*fps-round(start*fps))>.05 or end*fps>count+.51 or abs((end-start)*fps-n)>.51:
                    raise ValueError(f"映射帧数 {round((end-start)*fps)} / 应为 {n}，文件共 {count} 帧")
                row["videos"][k]=dict(file=rel,start=round(start*fps)/fps)
            except Exception as exc: err.append(k+" · "+str(exc)[:140])
        try:
            t=read_episode(root,row)
            s,a=np.asarray(t["observation.state"]),np.asarray(t["action"])
            if n<50: err.append("不足 50 帧")
            if s.shape!=(n,16) or a.shape!=(n,16) or not all(np.isfinite(x).all() for x in (s,a)): raise ValueError("维度或 NaN / Inf")
            if t["frame_index"]!=list(range(n)) or not np.allclose(t["timestamp"],np.arange(n)/fps,atol=.001,rtol=0): err.append("时间戳或帧序异常")
            if len(set(t["task_index"]))!=1: err.append("多任务轨迹需分离")
            row["task"]=str(tasks.get(t["task_index"][0]) or "")
            if not re.search("[a-zA-Z\u4e00-\u9fff]",row["task"]): warn.append("请补充语言指令")
            if not err and motion:
                row["timing"]=estimate_timing(row,s,fps,motion)
            for side,j in (("left",0),("right",7)):
                for k,x in (("状态",s),("动作",a)):
                    if np.max(abs(np.linalg.norm(x[:,j+3:j+7],axis=1)-1))>.05: err.append(side+k+"四元数异常")
                diff=np.linalg.norm(s[:,j:j+3]-a[:,j:j+3],axis=1)
                if "lock_"+side in m["reset"] or (np.max(np.ptp(s[:,j:j+3],axis=0))<.01 and diff.max()>.10):
                    locked.append(side+"_arm")
                    warn.append(side+" 锁臂或静止目标不一致，禁用对应动作监督")
                if diff.max()>.1: warn.append(f"{side} 目标与状态距离超过 0.1 的帧数 {int((diff>.1).sum())}")
            if m["reset"]=="unknown": warn.append("未解析到锁臂配置，请核对原始采集设置")
            if np.any((a[:,14:]<0)|(a[:,14:]>1)): warn.append("夹爪触发值超出 0–1")
            delta=abs(np.diff(a,axis=0))
            if len(delta):
                med=np.median(delta,axis=0)
                spikes=np.flatnonzero((delta>med+12*np.maximum(np.median(abs(delta-med),axis=0),1e-4)).any(axis=1))+1
                row["spikes"]=spikes[:100].tolist()
                if len(spikes): warn.append(f"候选动作突变 {len(spikes)} 帧")
        except Exception as exc: err.append(str(exc)[:160])
    by_file={}
    for r in results:
        for v in r["videos"].values(): by_file.setdefault(v["file"],[]).append((v["start"]*fps,r))
    for intervals in by_file.values():
        intervals.sort(key=lambda x:x[0])
        for (start,a),(end,b) in zip(intervals,intervals[1:]):
            if end+0.5<start+a["length"]:
                for r in (a,b): r["errors"].append("相邻轨迹视频区间重叠")
    return dict(id=m["id"],repo=m["repo"],session=m["session"],created=m["started"],reset=m["reset"],fps=fps,bytes=m["bytes"],
                frames=info["total_frames"],cameras=cams,episodes=results,status="ready")

def reviewed(inbox,plan):
    contract=plan["contract"]
    checked=set()
    for item in plan["items"]:
        root=inbox/item["snapshot"]
        if root not in checked:
            verify(root)
            checked.add(root)
        row=item["episode"]
        t=read_episode(root,row)
        doc=item["review"]
        for j,seg in enumerate(doc["segments"]):
            lo,hi=seg["start"],seg["end"]
            fps=plan["fps"]
            images={}
            for k in contract["views"].values():
                v=row["videos"][k]
                images[k]=video(safe(root,v["file"]),v["start"]+lo/fps,hi-lo,fps)
            yield dict(id=item["origin"]+":"+str(j),origin=item["origin"],batch=item["session"],success=doc["result"]=="success",
                       state=t["observation.state"][lo:hi],actions=t["action"][lo:hi],time=t["timestamp"][lo:hi],
                       tasks=[seg.get("task") or doc["task"]]*(hi-lo),images=images)
