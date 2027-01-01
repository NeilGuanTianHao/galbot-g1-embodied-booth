"""Backfill a derived, non-executable preview. Original observations remain untouched."""
import json
import sys
import numpy as np

from backend.core import D, PRO, db, get, need, read, write
from training.g1_preview import Preview
from training.put_guard import starts, evaluate
from training.shadow import JOB


def check():
    preview = Preview()
    reference = starts(PRO/"9e1648b1ba78473684b503554f164e25")
    for sid in sys.argv[1:]:
        with db() as c:
            r = get(c, "runtime",sid)
        need(r["status"]=="completed" and r["job"]==JOB and r["readonly"] is True,"Not a completed PUT test")
        p = D/"runtime"/sid
        need(read(p/"closed.json")["code"]==0,"Incomplete close")
        frames = {f["frame"]:f for f in map(json.loads,(p/"frames.jsonl").read_text().splitlines())}
        out = D/"runtime"/"guard-v1"/sid
        out.mkdir(mode=0o700,parents=True,exist_ok=True)
        stats = []
        with (p/"predictions.jsonl").open() as predictions:
            for line in predictions:
                record=json.loads(line)
                n=record["frame"]
                g=evaluate(preview,reference,frames[n],record)
                sim=g["sim"]
                values=np.array(g["values"])
                need(g["execution_allowed"] is False and np.all((values[:,7]>=0)&(values[:,7]<=100)),"Preview limits")
                write(out/f"{n}.json",dict(clock=record["clock"],guard=g))
                stats.append([record["sim"]["speed"]>0,sim["speed"]>0,g["clipped"]>0,
                              sim["angles"]>0,bool(sim["contacts"]),g["clipped"],"outside_start" in g["flags"],
                              record["sim"]["peak_rad_s"],sim["peak_rad_s"],g["end_error"],g["max_grip_change"]])
        need(len(stats)==r["summary"]["predictions"]>0,"Incomplete predictions")
        table=np.asarray(stats)
        keys="raw_speed speed grip_windows angles contacts clipped outside_start".split()
        result=dict(zip(keys,table[:,:7].sum(axis=0).astype(int).tolist()))
        result.update(zip("raw_peak peak end_error grip_delta".split(),table[:,7:].max(axis=0).tolist()))
        result.update(count=len(stats),session=sid)
        write(out/"summary.json",result)
        print(json.dumps(result),flush=True)


if __name__=="__main__":
    check()
