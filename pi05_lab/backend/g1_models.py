"""Explicitly mapped G1 versions. Model names and paths are never supplied by a browser."""
import http.client
import json
from pathlib import Path
from backend.core import EX, PRO, get, need, read

GRASP="d4bb2a482c0e42a3819363ad500ea15b"
PUT="42c9ff15997c499e9a80217079a06d55"
GRASP_ID=GRASP+"-59211"
ITEMS={
    "blue_cow":("蓝色牛","Grasp the blue cow with the left hand."),
    "red_tiger":("红色老虎","Grasp the red tiger with the left hand."),
    "yellow_chick":("黄色小鸡","Grasp the yellow chick with the left hand."),
    "basket":("放入篮筐","Put into basket with the left hand"),
}
KNOWN={GRASP_ID:(GRASP,59211,"GRASP",("blue_cow","red_tiger","yellow_chick")),
       **{f"{PUT}-{s}":(PUT,s,"PUT",("basket",)) for s in (12788,8526,4263)}}


def model(c,key):
    need(key in KNOWN,"不支持此模型版本")
    job,step,skill,targets=KNOWN[key]
    row=get(c,"models",key,True)
    cp=EX/job/"checkpoints"/str(step)
    cfg=read(EX/job/"config.json",{})
    assets=cp/"assets/g1/norm_stats.json"
    need(row and row["job"]==job and row["step"]==step and row["mode"]=="full"
         and not row["fixture"] and not row["archived"] and row["path"]==str(cp)
         and cfg.get("dataset")==row["dataset"] and (cp/"params/manifest.ocdbt").is_file()
         and (cp/"_CHECKPOINT_METADATA").is_file() and assets.is_file()
         and read(assets)==read(PRO/row["dataset"]/"assets/g1/norm_stats.json")!=None,
         "模型已归档或权重、归一化文件不完整")
    return dict(id=key,job=job,step=step,skill=skill,dataset=row["dataset"],
                targets=[dict(id=k,name=ITEMS[k][0]) for k in targets])


def selection(c,key,target):
    m=model(c,key)
    need(target in KNOWN[key][3],"模型与目标不匹配")
    return dict(model=key,job=m["job"],step=m["step"],dataset=m["dataset"],skill=m["skill"],
                arm="left",target=target,prompt=ITEMS[target][1])


def evaluator(prompt=None):
    conn=http.client.HTTPConnection("127.0.0.1",8099,timeout=.65)
    try:
        conn.request("GET","/health")
        r=conn.getresponse()
        data=json.loads(r.read(32768))
        need(r.status==200 and data["ok"] is True and data["job"]==GRASP and data["step"]==59211
             and Path(data["checkpoint"]).resolve()==(EX/GRASP/"checkpoints/59211").resolve()
             and (not prompt or prompt in data["prompts"]),"GRASP 推理服务的模型或指令不匹配")
        return str(data["device"])
    except (OSError,KeyError,TypeError,http.client.HTTPException,json.JSONDecodeError) as exc:
        raise ValueError("GRASP 推理服务暂不可用") from exc
    finally:
        conn.close()
