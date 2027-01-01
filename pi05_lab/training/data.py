import json
import numpy as np
import jax
from openpi.shared import normalize
from openpi.models import tokenizer,model
from openpi import transforms
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from types import SimpleNamespace

class Batches:
    def __init__(self,path,contract,horizon):
        self.path=path
        self.meta=json.loads((path/"quality.json").read_text())
        self.axes=contract.get("axes")
        self.views=contract["views"]
        self.horizon=horizon
        self.stats=normalize.load(path/"assets/g1")
        self.reader=LeRobotDataset("pi05/local",root=path/"lerobot",video_backend="pyav")
        self.tokenize=transforms.TokenizePrompt(tokenizer.PaligemmaTokenizer(200),discrete_state_input=True)
        self.indices={"train":[],"validation":[]}
        self.episodes=[]
        offset=0
        for i,row in enumerate(self.meta["episodes"]):
            self.episodes.append(np.load(path/f"ep{i}.npz")["actions"])
            self.indices[row["split"]].extend((i,j,offset+j) for j in range(row["length"]-horizon+1))
            offset+=row["length"]
        if not all(self.indices.values()): raise ValueError("Both train and validation require a complete action window")
    def data_config(self):
        return SimpleNamespace(norm_stats=self.stats,asset_id="g1")
    def item(self,key):
        i,j,idx=key
        row=self.reader[idx]
        images={}
        mask={}
        for view,k in zip(("base","left","right"),model.IMAGE_KEYS):
            cam=self.views.get(view)
            mask[k]=np.bool_(bool(cam))
            images[k]=(row[cam].numpy().transpose(1,2,0)*255).round().astype(np.uint8) if cam else np.zeros((224,224,3),np.uint8)
        data={"image":images,"image_mask":mask,"state":row["observation.state"].numpy(),"actions":self.episodes[i][j:j+self.horizon],"prompt":row["task"]}
        data=transforms.Normalize(self.stats,use_quantiles=True)(data)
        if self.axes:
            for k in ("state","actions"):
                arr=data[k]
                keep=np.zeros(arr.shape[-1],bool)
                keep[self.axes[k]]=True
                data[k]=np.where(keep,arr,np.float32(0))
        return transforms.PadStatesAndActions(32)(self.tokenize(data))
    def batch(self,keys,shard):
        data=jax.tree.map(lambda *a:np.stack(a),*[self.item(k) for k in keys])
        result=model.Observation.from_dict(data),data["actions"]
        return jax.tree.map(lambda x:jax.device_put(x,shard),result)
    def train(self,step,c,shard):
        keys=self.indices["train"]
        choices=np.random.default_rng(np.random.SeedSequence([c.seed,step])).integers(len(keys),size=c.batch_size)
        return self.batch([keys[i] for i in choices],shard)
    def valid(self,n):
        # Fixed first complete chunk per held-out episode for comparable offline evaluations.
        keys=[k for k in self.indices["validation"] if k[1]==0]
        for i in range(0,len(keys),n):
            real=keys[i:i+n]
            yield real,real+[real[-1]]*(n-len(real))
    def unscale(self,a):
        s=self.stats["actions"]
        result=(np.asarray(a)[...,:self.meta["action_dim"]]+1)/2*(s.q99-s.q01+1e-6)+s.q01
        return result[...,self.axes["actions"]] if self.axes else result
