"""Compute preview-only timing metadata for existing ready three-view snapshots."""
from backend.core import db,rows,get,put,event
from backend.intake import INBOX
from adapters.studio import inspect
import sys,json

def run(apply):
    with db() as c: captures=rows(c,"captures",10000)
    for cap in captures:
        if cap["status"]!="ready" or len(cap["cameras"])!=3: continue
        if all("timing" in e or e["errors"] for e in cap["episodes"]): continue
        checked=inspect(INBOX/cap["id"])
        profiles={}
        for old,new in zip(cap["episodes"],checked["episodes"],strict=True):
            if any(old[k]!=new[k] for k in ("index","videos","length","data","errors")):
                raise ValueError("Source mapping or QA changed, refusing to modify "+cap["id"])
            if not old["errors"]: profiles[old["index"]]=new.get("timing")
        print(json.dumps({"repo":cap["repo"],"profiles":profiles}),flush=True)
        if apply:
            with db(True) as c:
                current=get(c,"captures",cap["id"])
                if current!=cap: raise RuntimeError("Concurrent snapshot update")
                for e in current["episodes"]:
                    if e["index"] in profiles: e["timing"]=profiles[e["index"]]
                put(c,"captures",current)
                event(c,"Preview timing · "+cap["repo"]+" · "+str(len(profiles)))
if __name__=="__main__": run(sys.argv[1:]==["--apply"])
