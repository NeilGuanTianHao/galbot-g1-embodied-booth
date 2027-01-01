from pathlib import Path
import json,sys,os,subprocess
from training.runner import make,main,D,dump
mode=sys.argv[1]
gpus=list(map(int,os.environ["CUDA_VISIBLE_DEVICES"].split(",")))
name=sys.argv[2]
ds="fixture1"
path=D/"experiments"/name
(path/"evaluation").mkdir(parents=True,exist_ok=False)
contract=json.loads((D/"datasets/processed"/ds/"quality.json").read_text())["source"]
cfg=dict(name=name,mode=mode,gpus=gpus,fsdp=len(gpus),batch=len(gpus),dataset=ds,lr=2.5e-5,steps=3,save=2,validation=2,warmup=1000,seed=42,contract=contract,fixture=True)
for kind in ("full","lora"):
    for n in (1,2):
        c=make({**cfg,"mode":kind,"fsdp":n,"batch":n})
        print("CONFIG",c.name,c.fsdp_devices,c.model.pi05)
if len(sys.argv)>3: cfg["resume"]=dict(job=sys.argv[3],step=2)
dump(path/"config.json",cfg)
main(path,3 if "resume" in cfg else 2)
