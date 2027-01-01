"""Opt-in GRASP V2 sampling and evaluation. Keeps the V1 episode split and statistics."""
from collections import Counter, defaultdict
import numpy as np

VERSION="ecf2285b8d874d6492d266fd9589fa22"
PROTOCOL="grasp-v2-sweep-1"


class Sweep:
    def __init__(self,data,seed):
        self.data=data
        self.seed=seed
        self.epoch=None
        self.keys=data.indices["train"]
        if len(self.keys)!=39474 or len(set(self.keys))!=39474 or len(data.indices["validation"])!=4590:
            raise ValueError("Unexpected GRASP V2 loader")
        meta=data.meta["episodes"]
        splits={s:{i for i,_,_ in data.indices[s]} for s in ("train","validation")}
        for field in ("id","origin"):
            if {meta[i][field] for i in splits["train"]}&{meta[i][field] for i in splits["validation"]}:
                raise ValueError("Episode leakage")
        counts=Counter(meta[i]["task"] for i in splits["validation"])
        if sorted(counts.values())!=[6,6,6] or len(splits["train"])!=157:
            raise ValueError("Invalid split")
        rng=np.random.default_rng(seed)
        self.groups=[]
        for split in ("validation","train"):
            by_task=defaultdict(list)
            for i in sorted(splits[split]):
                by_task[meta[i]["task"]].append(i)
            chosen=sorted(int(i) for ids in by_task.values() for i in rng.choice(ids,6,replace=False))
            by_id=defaultdict(list)
            for k in data.indices[split]:
                by_id[k[0]].append(k)
            anchors=defaultdict(list)
            for i in chosen:
                keys=by_id[i]
                close=np.flatnonzero(data.episodes[i][:,7]<50)
                if not len(close):
                    raise ValueError(f"Missing gripper event in episode {i}")
                for label,j in (("start",0),("middle",len(keys)//2),
                                ("closing",min(len(keys)-1,max(0,int(close[0])-25))),
                                ("end",len(keys)-1)):
                    anchors[label].append(keys[j])
            for label,keys in anchors.items():
                self.groups.append((split,label,keys))

    def sample(self,step):
        epoch,offset=divmod(step*2,len(self.keys))
        if epoch!=self.epoch:
            self.order=np.random.default_rng(np.random.SeedSequence([self.seed,epoch])).permutation(len(self.keys))
            self.epoch=epoch
        return [self.keys[i] for i in self.order[offset:offset+2]]

    def validation(self):
        for split,label,keys in self.groups:
            for j in range(0,len(keys),2):
                yield split,label,keys[j:j+2],keys[j:j+2]


def summarize(rows):
    out={}
    for split,field in [("validation","validation"),("train","train_eval")]:
        sub=[r for r in rows if r["split"]==split]
        if len(sub)!=72:raise ValueError("Incomplete evaluation")
        axes=np.asarray([r["axis_mae"] for r in sub])
        out[field+"_loss"]=float(np.mean([r["validation_loss"] for r in sub]))
        out[field+"_arm_mae_rad"]=float(axes[:,:7].mean())
        out[field+"_gripper_mae"]=float(axes[:,7].mean())
        out[field+"_start_loss"]=float(np.mean([r["validation_loss"] for r in sub if r["anchor"]=="start"]))
        if split=="validation":
            out["action_mae"]=float(np.mean([r["mae"] for r in sub]))
    if not all(np.isfinite(x) for x in out.values()):raise ValueError("Nonfinite validation")
    return out
