
"""Read selected MCAP samples and original camera frames, with explicit timestamp limits."""
from pathlib import Path
import hashlib
import re
import av
import numpy as np
from mcap.reader import make_reader
from adapters.mcap_schema import VIEWS, FPS, TOPICS, model
from adapters.sources import safe, rgb
from backend.core import D, need, read
from backend.mcap_rules import JOINTS, CAMERAS

SENSOR,TARGET = TOPICS[3:5]
ARM,GRIP = "left_arm","left_gripper"


def select_samples(samples, grid, limit_ms, previous=False):
    clock = np.array([t for t,_ in samples],dtype=np.int64)
    values = np.asarray([v for _,v in samples],dtype=np.float32)
    need(len(clock)>1 and np.all(np.diff(clock)>0), "传感器或控制目标时间戳缺失或倒序")
    need(np.isfinite(values).all(),"非有限关节数值")
    if previous:
        ids = np.searchsorted(clock,grid,side="right")-1
        need(ids.min()>=0, "起始帧没有已发出的控制目标")
    else:
        r = np.searchsorted(clock,grid).clip(1,len(clock)-1)
        ids = np.where(clock[r]-grid < grid-clock[r-1],r,r-1)
    delta = np.abs(clock[ids]-grid)
    need(delta.max() <= limit_ms*10**6, f"时间偏差超过 {limit_ms} ms，禁止跨缺口补值")
    return values[ids], float(delta.max()) / 1e9


def extract(inbox, item, views, decode=True):
    episode = item["episode"]
    source = episode["source_segment"]
    digest = item["raw_sha256"]
    filename = Path(source["file"]).name
    need(re.fullmatch(r"seg_\d+\.mcap", filename) and re.fullmatch("[a-f0-9]{64}",digest),"原件路径异常")
    location = Path(digest)/item["repo"].split("/")[-1]/filename
    path = safe(D/"datasets/raw/data1219", location)
    with path.open("rb") as f:
        need(hashlib.file_digest(f,"sha256").hexdigest()==episode["mcap_sha256"],"原始 MCAP 摘要变化")
    mapping = read(safe(inbox.parent/"mcap-review",f"{item['snapshot']}/{episode['index']:04d}/mapping.json"))
    grid = np.asarray(mapping["preview_ns"],dtype=np.int64)
    expected = episode["preview_start_ns"]+(np.arange(episode["length"],dtype=np.int64)*10**9+FPS//2)//FPS
    need(np.array_equal(grid,expected) and int(grid[-1])==episode["preview_end_ns"],"审核帧映射不一致")
    need(source["start_ns"]<=grid[0] and grid[-1]<=source["end_ns"],"审核片段超界")
    topics = {VIEWS[cam]:cam for cam in views.values()}
    samples = {"state":[],ARM:[],GRIP:[]}
    times = {k:[] for k in topics}
    selected = {k:set(mapping["indices"][k]) for k in topics}
    frames = {k:{} for k in topics}
    codecs = {}
    classes = {}

    def unpack(k,packet):
        try:
            for frame in codecs[k].decode(packet):
                if frame.pts in selected[k]:
                    need(frame.width<=4096 and frame.height<=2160,"视频分辨率异常")
                    scale = min(224/frame.width,224/frame.height)
                    resized = frame.reformat(width=round(frame.width*scale),height=round(frame.height*scale),format="rgb24")
                    frames[k][frame.pts] = rgb(resized.to_ndarray())
        except av.error.InvalidDataError:
            # The first packets of an exported segment can precede its first IDR.
            # Every frame actually selected for the dataset must decode below.
            if not frames[k]:
                return
            raise

    with path.open("rb") as f:
        for schema,channel,message in make_reader(f,validate_crcs=True).iter_messages(topics=[SENSOR,TARGET,*topics]):
            k = channel.topic
            if schema.id not in classes:
                classes[schema.id] = model(schema)
            msg = classes[schema.id].FromString(message.data)
            t = msg.header.timestamp
            ns = t.sec*10**9+t.nanosec
            if k == SENSOR:
                data = msg.joint_sensor_map
                need(ARM in data and GRIP in data,"缺少左臂或左夹爪反馈")
                names = list(data[ARM].name)+list(data[GRIP].name)
                values = list(data[ARM].position)+list(data[GRIP].position)
                need(names==JOINTS and len(values)==8,"关节顺序或反馈维度变化")
                samples["state"].append((ns,values))
            elif k == TARGET:
                for part,group in msg.target_group_trajectory_map.items():
                    need(part in (ARM,GRIP),"出现额外控制部位，请重新核对映射")
                    config=group.target_config
                    channels=7 if part==ARM else 1
                    need(config.target_type==8 and config.target_data==(1 if part==ARM else 11),"目标类型变化")
                    need(len(group.group_commands)==1,"出现多组控制目标")
                    joints=group.group_commands[0].joint_commands
                    # Proto3 scalar position has no presence bit. Zero is a valid command.
                    need(len(joints)==channels,"控制目标维度异常")
                    samples[part].append((ns,[j.position for j in joints]))
            else:
                times[k].append(ns)
                if decode:
                    need(msg.format=="H264","源视频编码变化")
                    if k not in codecs:
                        codecs[k]=av.CodecContext.create("h264","r")
                        codecs[k].thread_count=1
                    packet=av.Packet(msg.data)
                    packet.pts=len(times[k])-1
                    unpack(k,packet)
    for k in codecs:
        unpack(k,None)
    state,state_error=select_samples(samples["state"],grid,12)
    arm,arm_error=select_samples(samples[ARM],grid,34,True)
    grip,grip_error=select_samples(samples[GRIP],grid,100,True)
    errors={"state":state_error,"actions":max(arm_error,grip_error),"arm":arm_error,"gripper":grip_error}
    images={}
    for k,cam in topics.items():
        ids=np.asarray(mapping["indices"][k],dtype=np.int64)
        need(ids.shape==grid.shape and ids.min()>=0 and ids.max()<len(times[k]) and np.all(np.diff(ids)>=0),"相机选帧索引错误")
        need(mapping["topic_ns"][k]==times[k],"相机时间戳与原件不一致")
        errors[cam]=float(abs(np.asarray(times[k],dtype=np.int64)[ids]-grid).max())/1e9
        need(errors[cam]<=.020,"相机选帧偏差超过 20 ms")
        if decode:
            need(selected[k]==frames[k].keys(),"原件缺少审核所选视频帧")
            images[cam]=[frames[k][j] for j in ids]
    return state,np.concatenate([arm,grip],axis=1),images,errors


def reviewed(inbox,plan):
    views=plan["contract"]["views"]
    need(plan["fps"]==FPS and views.get("base") and all(CAMERAS.get(k)==v for k,v in views.items()),"MCAP 相机映射不符")
    for item in plan["items"]:
        try:
            state,actions,images,errors=extract(inbox,item,views)
        except Exception as exc:
            raise ValueError(f"{item['repo']} EP {item['episode']['index']} · {exc}") from exc
        review=item["review"]
        for i,seg in enumerate(review["segments"]):
            lo,hi=seg["start"],seg["end"]
            need(0<=lo<hi<=len(state) and hi-lo>=50,"复核区间无效")
            yield dict(id=item["origin"]+":"+str(i),origin=item["origin"],batch=item["session"],
                       success=review["result"]=="success",state=state[lo:hi],actions=actions[lo:hi],
                       time=np.arange(hi-lo)/FPS,tasks=[seg.get("task") or review["task"]]*(hi-lo),
                       images={cam:iter(seq[lo:hi]) for cam,seq in images.items()},alignment_errors=errors)
