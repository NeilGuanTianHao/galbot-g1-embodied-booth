"""Read-only LeRobot timing audit for Data Studio snapshots. Does not adjust camera offsets."""
import json,sys
from pathlib import Path
import av
import numpy as np
import pyarrow.parquet as pq

def audit(root):
    info=json.loads((root/"meta/info.json").read_text())
    fps=info["fps"]
    cams=[k for k,v in info["features"].items() if v.get("dtype")=="video"]
    packets={}
    records=[]
    for p in sorted(root.glob("meta/episodes/*/*.parquet")):
        for ep in pq.read_table(p).to_pylist():
            key=ep["episode_index"]
            n=ep["length"]
            data=root/f"data/chunk-{ep['data/chunk_index']:03}/file-{ep['data/file_index']:03}.parquet"
            t=pq.read_table(data,columns=["timestamp","frame_index"],filters=[("episode_index","=",key)])
            errors=[]
            if t["frame_index"].to_pylist()!=list(range(n)) or not np.allclose(t["timestamp"].to_numpy(),np.arange(n)/fps,rtol=0,atol=.001):
                errors.append("state timeline")
            views={}
            for k in cams:
                v="videos/"+k+"/"
                file=f"{v}chunk-{ep[v+'chunk_index']:03}/file-{ep[v+'file_index']:03}.mp4"
                a,b=ep[v+"from_timestamp"],ep[v+"to_timestamp"]
                lo,hi=round(a*fps),round(b*fps)
                if file not in packets:
                    with av.open(str(root/file)) as src:
                        stream=src.streams.video[0]
                        pts=sorted(float(x.pts*stream.time_base) for x in src.demux(stream) if x.pts is not None)
                        packets[file]=np.array(pts)
                times=packets[file][lo:hi]
                err=float(np.max(np.abs(times*fps-np.arange(lo,hi)))) if len(times)==hi-lo and len(times) else None
                if err is None or err>.05 or hi-lo!=n or abs(lo-a*fps)>.05 or abs(hi-b*fps)>.05:
                    errors.append(k)
                views[k]=dict(file=file,lo=lo,hi=hi,pts_error_frames=err)
            records.append(dict(ep=key,n=n,views=views,errors=errors))
    return dict(repo=json.loads((root/"snapshot.json").read_text())["repo"],fps=fps,episodes=records,
                columns=pq.read_schema(next(root.glob("data/*/*.parquet"))).names)

if __name__=="__main__":
    docs=[]
    for root in map(Path,sys.argv[1:]):
        doc=audit(root)
        docs.append(doc)
        eps=doc["episodes"]
        print(doc["repo"],"total",len(eps),"OK",sum(not e["errors"] for e in eps),"bad",
              [(e["ep"],e["n"],[v["hi"]-v["lo"] for v in e["views"].values()]) for e in eps if e["errors"]],
              "different starts",sum(len(set(v["lo"] for v in e["views"].values()))>1 for e in eps),
              "max pts error frames",max(v["pts_error_frames"] or 0 for e in eps for v in e["views"].values()),file=sys.stderr)
    print(json.dumps(docs,allow_nan=False))
