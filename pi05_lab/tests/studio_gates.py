"""Report only complete, finite, optimizer-updated Mask trials with committed Orbax directories."""
from backend.core import *
import math
def verify():
    report={}
    with db() as c:
        for j in rows(c,"jobs",10000):
            cfg=j["config"]
            if cfg["dataset"]!="studio-fixture-v11" or not cfg["fixture"] or j["status"]!="completed": continue
            root=EX/j["id"]
            meta=read(root/"metadata.json")
            mode=cfg["mode"]
            key=mode+str(cfg["fsdp"])
            if key in report or cfg.get("resume"): continue
            assert meta["changed"] and meta["axes"]==cfg["contract"]["axes"]
            assert (meta["total"]==meta["trainable"])==(mode=="full")
            assert cfg["fsdp"]==1 or len(meta["sharded"])>0
            rec=[json.loads(l) for l in (root/"metrics.jsonl").read_text().splitlines()]
            assert len(rec)>=2 and all(math.isfinite(r["loss"]) for r in rec)
            ev=read(root/"evaluation"/"2.json")
            assert ev["axes"]==meta["axes"] and len(ev["episodes"][0]["axis_mae"])==len(meta["axes"]["actions"])
            saved=get(c,"models",j["id"]+"-2")
            assert (Path(saved["path"])/"_CHECKPOINT_METADATA").is_file()
            report[key]=dict(status="PASS",fixture=True,job=j["id"],axes=meta["axes"],updates=len(meta["changed"]),
                trainable=meta["trainable"],shards=len(meta["sharded"]),loss=[r["loss"] for r in rec],
                validation_loss=rec[-1]["validation_loss"],action_mae=rec[-1]["action_mae"],step=2,checkpoint=saved["path"])
    return report
if __name__=="__main__": print(json.dumps(verify(),indent=2,allow_nan=False))
