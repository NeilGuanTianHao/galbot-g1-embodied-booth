"""Aggregate real timing records without changing model or checkpoint metadata."""
import statistics
from backend.core import EX,read,json,PRO,P

def collect_summary(job):
    path=EX/job["id"]
    metrics=path/"metrics.jsonl"
    if not metrics.exists():return {}
    a=[json.loads(x) for x in metrics.read_text().splitlines()]
    if len(a)<2:return {}
    cfg=job["config"]
    saves={x["step"]:x for x in (read(f) for f in path.glob("saved-*.json"))}
    meta=read(path/"metadata.json",{})
    wall=[y["time"]-x["time"] for x,y in zip(a,a[1:]) if not x.get("validation_seconds") and x["step"] not in saves and x!=a[0]]
    median=statistics.median
    t=median(wall or [x["seconds"] for x in a[1:]])
    peaks=meta.get("peak_bytes",[])
    q=read(PRO/cfg["dataset"]/"quality.json",{})
    return dict(commit=meta.get("openpi","").splitlines()[0] if meta.get("openpi") else None,
        tasks=sorted(set(e["task"] for e in q.get("episodes",[]))),frames=q.get("frames"),
        valid_episodes=sum(1 for e in q.get("episodes",[]) if e["split"]=="validation" and e["length"]>=50),
        wall=t,throughput=cfg["batch"]/t,init=a[0]["time"]-job["started"],steps=len(a),
        elapsed=meta.get("ended",a[-1]["time"])-job["started"],peak_mib=[(x or 0)/2**20 for x in peaks],
        validation=median([x["validation_seconds"] for x in a if x.get("validation_seconds")] or [0]),
        save=median([x["seconds"] for x in saves.values() if x.get("seconds")] or [0]),
        checkpoints=list(saves),last_loss=a[-1]["loss"],validation_loss=a[-1].get("validation_loss"))
