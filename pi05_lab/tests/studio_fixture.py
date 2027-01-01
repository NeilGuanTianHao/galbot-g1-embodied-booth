"""Build a local synthetic v3 capture. No robot connection."""
import json,os,time,sqlite3
from pathlib import Path
import numpy as np
import av
import pyarrow as pa
import pyarrow.parquet as pq
from adapters.studio import FIELDS
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from ebp_snapshot import closed,snapshot

def make(base):
    inbox=base/"inbox"
    root=base/"ebp"/"fixture"/"plush"
    inbox.mkdir(parents=True)
    def path(name):
        f=root/name
        f.parent.mkdir(parents=True,exist_ok=True)
        return f
    cams=["observation.images."+k for k in ("head","left_hand","right_hand")]
    features={k:dict(dtype="video") for k in cams}
    for k in ["action","observation.state"]: features[k]=dict(dtype="float32",names=FIELDS)
    n=66
    episodes=3
    fps=30
    info=dict(features=features,robot_type="galbot_g1",codebase_version="v3.0",fps=fps,total_frames=n*episodes,total_episodes=episodes)
    path("meta/info.json").write_text(json.dumps(info))
    eps=[]
    for i in range(episodes):
        e=dict(episode_index=i,length=n)
        e.update({"data/chunk_index":0,"data/file_index":0})
        for k in cams:
            v="videos/"+k+"/"
            e.update({v+"from_timestamp":i*n/fps,v+"to_timestamp":((i+1)*n+int(i==2)*6)/fps,v+"chunk_index":0,v+"file_index":0})
        eps.append(e)
    pq.write_table(pa.Table.from_pylist(eps),path("meta/episodes/chunk-000/file-000.parquet"))
    pq.write_table(pa.table(dict(task_index=[0],task=["001-1217"])),path("meta/tasks.parquet"))
    x=np.zeros((episodes*n,16),np.float32)
    x[:,6]=x[:,13]=1
    x[:,0]=np.sin(np.arange(len(x))/15)*.1
    a=x.copy()
    a[:,7]=.51
    f=np.tile(np.arange(n),episodes)
    data={"action":a.tolist(),"observation.state":x.tolist(),"timestamp":f/fps,"task_index":f*0,
          "frame_index":f,"episode_index":np.arange(len(f))//n}
    pq.write_table(pa.table(data),path("data/chunk-000/file-000.parquet"))
    for j,k in enumerate(cams):
        with av.open(str(path(f"videos/{k}/chunk-000/file-000.mp4")),"w") as fp:
            st=fp.add_stream("libsvtav1",rate=fps,options={"preset":"12","svtav1-params":"lp=2"})
            st.width,st.height=320,192
            st.pix_fmt="yuv420p"
            for i in range(len(f)):
                img=np.zeros((192,320,3),np.uint8)+30
                img[60:120,(2*i)%240:(2*i)%240+60,j]=222
                for p in st.encode(av.VideoFrame.from_ndarray(img,format="rgb24")): fp.mux(p)
            for p in st.encode(): fp.mux(p)
    for p in root.rglob("*"): os.utime(p,(time.time()-100,time.time()-100))
    db=base/"fake.sqlite"
    with sqlite3.connect(db) as c:
        c.execute("create table sessions(id,kind,status,metadata,command,started_at,created_at,finished_at)")
        c.execute("insert into sessions values(?,?,?,?,?,?,?,?)",("fixture","recording","succeeded",json.dumps(dict(dataset="fixture/plush")),"--robot.reset_pose=lock_right",1800000000,1800000000,1800000100))
    s=closed(db)[0]
    assert snapshot(base/"ebp",inbox,s,lambda:True)=="copied"
    return next(p for p in inbox.iterdir() if p.is_dir() and len(p.name)==64)

if __name__=="__main__":
    import sys
    from adapters.studio import inspect
    p=make(Path(sys.argv[1]))
    print(p)
    r=inspect(p)
    print([e["errors"] for e in r["episodes"]])
    assert [bool(e["errors"]) for e in r["episodes"]]==[False,False,True]
    assert r["episodes"][0]["locked"]==["right_arm"]
