"""CPU verification of local converted samples. Never fits or loads a policy."""
import json, os
from pathlib import Path

assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
import numpy as np
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from openpi.shared import normalize

def verify(path):
    quality=json.loads((path/"quality.json").read_text())
    reader=LeRobotDataset("pi05/local",root=path/"lerobot",video_backend="pyav")
    stats=normalize.load(path/"assets/g1")
    train=[]
    index=0
    for i,e in enumerate(quality["episodes"]):
        with np.load(path/f"ep{i}.npz",allow_pickle=False) as z:
            vectors={name:z[name] for name in ("state","actions","timestamp")}
        if e["split"]=="train": train.append(vectors)
        for j in range(e["length"]):
            row=reader[index]
            assert int(row["episode_index"])==i and int(row["frame_index"])==j
            assert row["task"]==e["task"]
            assert abs(float(row["timestamp"])-(vectors["timestamp"][j]-vectors["timestamp"][0]))<.001
            for key,col in [("action","actions"),("observation.state","state")]:
                np.testing.assert_allclose(row[key].numpy(),vectors[col][j],atol=1e-6)
            for k in quality["cameras"]:
                arr=row[k].numpy()
                assert arr.shape==(3,224,224) and 0<=arr.min()<=arr.max()<=1
            index+=1
    assert index==quality["frames"]==reader.num_frames
    for key in ("state","actions"):
        v=np.concatenate([s[key] for s in train])
        for k,ref in [("mean",v.mean(0)),("std",v.std(0)),("q01",np.quantile(v,.01,axis=0)),("q99",np.quantile(v,.99,axis=0))]:
            np.testing.assert_allclose(getattr(stats[key],k),ref,atol=1e-6)
    return dict(status="PASS",frames=index,views=len(quality["cameras"]),episodes=len(quality["episodes"]),
                train_stats_frames=len(v),missing_success=quality["missing_success"],stats="train only")
if __name__=="__main__":
    root=Path("/data/pi05-g1/datasets/processed")
    result={name:verify(root/name) for name in ("fixture1","history-2")}
    print(json.dumps(result,indent=2))
