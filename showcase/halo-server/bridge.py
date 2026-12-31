from server import app,qwen
import asyncio,json,base64,uuid,statistics
from pathlib import Path
from typing import Literal
from fastapi import HTTPException
from pydantic import BaseModel

class Check(BaseModel):
    skill:Literal["GRASP","PUT"]
    source:Literal["live","replay"]
    toy:Literal["blue cow","red tiger","yellow chick"]
    id:uuid.UUID

root=Path('/data/pi05-g1/runtime')
busy=asyncio.Lock()
@app.post('/halo/check')
async def check(c:Check):
    if busy.locked():raise HTTPException(409,'GPU busy')
    async with busy:
        p=root/c.id.hex
        if p.exists():raise HTTPException(409,'duplicate')
        p.mkdir(mode=0o750)
        import shutil
        shutil.chown(p,user='pi05',group='pi05')
        step=59211 if c.skill=='GRASP' else 12788
        (p/'spec.json').write_text(json.dumps(dict(step=step,readonly=True,**c.model_dump(mode='json'))))
        with (p/'gpu.log').open('wb') as log:
            proc=await asyncio.create_subprocess_exec('runuser','-u','pi05','--','bash','-c',
                'source /opt/pi05-g1/scripts/env.sh && export CUDA_VISIBLE_DEVICES=1 && exec "$T" /opt/halo-v2/predict.py "$@"',
                'halo',p.name,c.skill,c.source,c.toy,stdout=log,stderr=log)
            try:
                await asyncio.wait_for(proc.wait(),300)
            except (asyncio.TimeoutError,asyncio.CancelledError):
                proc.terminate()
                await proc.wait()
                raise
            finally:(p/'stop').touch()
        if proc.returncode or not (p/'vision.jpg').exists():raise HTTPException(503,'预测未完成 '+p.name)
        rows=json.loads((p/'replay.json').read_text()) if c.source=='replay' else [json.loads(x) for x in (p/'predictions.jsonl').read_text().splitlines()]
        image='data:image/jpeg;base64,'+base64.b64encode((p/'vision.jpg').read_bytes()).decode()
        try:
            vision,_=await qwen('只描述这三幅相机画面里实际可见的玩偶、颜色和位置。无法辨认就说明。',image,[])
        except Exception:vision='视觉模型不可用'
        result=dict(step=step,frames=len(rows),ms=statistics.median(r['inference_ms'] for r in rows),vision=vision,
                    grip_out=sum(r['grip_out'] for r in rows),shape=[50,8],**c.model_dump(mode='json'))
        (p/'halo.json').write_text(json.dumps(result))
        return result
@app.post('/halo/cancel/{i}')
def cancel(i:uuid.UUID):
    p=root/i.hex
    if p.is_dir() and json.loads((p/'spec.json').read_text()).get('id')==str(i):
        (p/'stop').touch()
    return {'cancelled':True}
