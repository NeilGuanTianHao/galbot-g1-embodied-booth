"""Shadow-only GRASP and PUT evaluation. File inputs only. No SDK or command transport."""
import sys
from backend.core import *
from backend.mcap_rules import CAMERAS


import fcntl
from PIL import Image
SKILL, SOURCE, TOY = sys.argv[2:]
assert SOURCE in ('live','replay')
assert TOY in ('blue cow','red tiger','yellow chick')
JOB, STEP = {'PUT':('42c9ff15997c499e9a80217079a06d55',12788),
             'GRASP':('d4bb2a482c0e42a3819363ad500ea15b',59211)}[SKILL]
PROMPT='Put into basket with the left hand' if SKILL=='PUT' else f'Grasp the {TOY} with the left hand.'
def main(i):
    need(re.fullmatch('[0-9a-f]{32}',i),'id')
    p=D/'runtime'/i
    spec=read(p/'spec.json')
    step=spec['step']
    need(step==STEP and spec['readonly'] is True,'shadow only')
    job=EX/JOB
    cp=(job/'checkpoints'/str(step)).resolve()
    cfg=read(job/'config.json')
    need(cfg['contract']['views']==CAMERAS and cfg['contract']['axes']==dict(state=list(range(8)),actions=list(range(8))),'input mapping')
    need(cfg['mode']=='full' and not cfg['fixture'] and cfg.get('ema',True),'checkpoint')
    root=PRO/cfg['dataset']
    need(read(cp/'assets/g1/norm_stats.json')==read(root/'assets/g1/norm_stats.json')!=None,'normalization')
    def stage(message):
        print(message,flush=True)
        write(p/'stage.json',dict(message=message,time=now()))
    stage('检查训练契约与 GPU')
    import jax
    import numpy as np
    from training.runner import make,Batches
    from training.g1_preview import Preview
    from openpi.models import model
    from openpi import transforms
    from openpi.shared.nnx_utils import module_jit
    need(jax.default_backend()=='gpu' and len(jax.devices())==1,'single GPU required')
    preview=Preview()
    ds=Batches(root,cfg['contract'],50)
    need(any(x['task']==PROMPT for x in ds.meta['episodes']),'prompt')
    norm=ds.stats
    stage('加载 Full EMA 权重 · '+str(step))
    net=make(cfg).model.load(model.restore_params(cp/'params'),remove_extra_params=False)
    net.eval()
    sample=module_jit(net.sample_actions)
    def predict(obs):
        y=np.asarray(sample(jax.random.key(173),obs))
        need(y.shape==(1,50,32) and not y[...,8:].any() and np.isfinite(y).all(),'invalid model output')
        s=norm['actions']
        pred=(y[0,:,:8]+1)/2*(s.q99-s.q01+1e-6)+s.q01
        need(pred.shape==(50,8) and np.isfinite(pred).all(),'invalid prediction')
        return pred
    stage('编译推理 · 使用验证集预热')
    def observation(data):
        return model.Observation.from_dict(jax.tree.map(lambda x:jax.device_put(np.expand_dims(x,0)),data))
    keys=[k for k in ds.indices['validation'] if ds.meta['episodes'][k[0]]['task']==PROMPT]
    need(keys,'no matching validation episode')
    warm=ds.item(keys[0])
    warm.pop('actions')
    predict(observation(warm))
    stage('GPU 就绪 · 等待同步观测')
    write(p/'ready.json',dict(time=now(),device=jax.devices()[0].device_kind,prompt=PROMPT,seed=173))
    if SOURCE=='replay':
        rows=[]
        for key in keys[:6]:
            need(not (p/'stop').exists(),'cancelled')
            data=ds.item(key)
            data.pop('actions')
            images=list(data['image'].values())
            need(all(x.shape==(224,224,3) and x.std()>1 for x in images),'camera')
            if not rows: Image.fromarray(np.hstack(images)).save(p/'vision.jpg')
            start=time.monotonic()
            pred=predict(observation(data))
            rows.append(dict(episode=key[0],frame=key[1],inference_ms=round((time.monotonic()-start)*1000,2),action=pred.tolist(),grip_out=int(((pred[:,7]<0)|(pred[:,7]>100)).sum())))
        write(p/'replay.json',rows)
        return
    prev=0
    start=last=time.monotonic()
    while not (p/'stop').exists():
        if read(p/'failure.json'):raise ValueError('observer unavailable')
        if not prev or time.monotonic()-last<3:write(D/'runtime'/'lease.json',dict(id=i,time=now()))
        t=time.monotonic()
        need(t-last<(4 if prev else 30) and t-start<220,'observation timeout')
        if not (p/'input.npz').exists() or read(p/'frame.json',{}).get('frame',0)<=prev:
            time.sleep(.012)
            continue
        with np.load(p/'input.npz',allow_pickle=False) as src:
            meta=json.loads(str(src['meta']))
            images={k:src[v] for k,v in zip(model.IMAGE_KEYS,('base','left','right'),strict=True)}
        need(meta['device']=='G1' and meta['frame']>prev and meta['skew']<=20 and meta['joint_skew']<=12,'synchronization')
        need(all(x.shape==(224,224,3) and x.dtype==np.uint8 and x.std()>1 for x in images.values()),'invalid image')
        need(0<=time.monotonic()-meta['arrival']<.65,'stale input')
        prev=meta['frame']
        last=t
        state=np.array(meta['state'],np.float32)
        need(state.shape==(8,) and np.isfinite(state).all(),'state')
        state[-1]*=1000 # tentative mm proxy, never a calibrated command
        obs=dict(image=images,image_mask={k:np.bool_(True) for k in images},state=state,prompt=PROMPT)
        data=transforms.PadStatesAndActions(32)(ds.tokenize(transforms.Normalize(norm,use_quantiles=True)(obs)))
        inp=observation(data)
        beg=time.monotonic()
        pred=predict(inp)
        ms=round((time.monotonic()-beg)*1000,2)
        sim=preview.check(meta['pose'],pred)
        need(not sim.get('missing'),'incomplete pose')
        age=round((time.monotonic()-meta['arrival'])*1000,2)
        if (p/'stop').exists():break
        if age>=650:
            print('discard stale frame',prev,age,flush=True)
            continue
        s=norm['state']
        record=dict(frame=prev,time=now(),clock=str(meta['clock']['base']),state=state.tolist(),action=pred.round(6).tolist(),
                    inference_ms=ms,age_ms=age,first_rad=round(float(np.abs(pred[0,:7]-state[:7]).max()),5),
                    grip_out=int(((pred[:,7]<0)|(pred[:,7]>100)).sum()),sim=sim,
                    ood=np.flatnonzero((state<s.q01)|(state>s.q99)).tolist())
        with (p/'predictions.jsonl').open('a') as f:print(json.dumps(record,allow_nan=False,separators=(',',':')),file=f)
        write(p/'prediction.json',record)

        if not (p/'vision.jpg').exists(): Image.fromarray(np.hstack(list(images.values()))).save(p/'vision.jpg')
        if len((p/'predictions.jsonl').read_text().splitlines())>=6:return

if __name__=='__main__':
    p=D/'runtime'/sys.argv[1]
    with (D/'logs/put-shadow.lock').open('a') as mutex:
        for attempt in range(40):
            try:
                fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if attempt==39 or (p/"stop").exists():raise
                time.sleep(.5)
        try:
            card=next(c for c in gpu() if c['index']==1)
            for _ in range(30):
                need(not (p/'stop').exists(),'cancelled')
                if card['util']<15:break
                time.sleep(1)
                card=next(c for c in gpu() if c['index']==1)
            need(card['free']>32000 and card['util']<15,'GPU busy')
            need(all('18103' in Path(f"/proc/{j['pid']}/cmdline").read_bytes().decode(errors='ignore') for j in card['processes']),'GPU occupied')
            main(sys.argv[1])
        finally:
            (p/'stop').touch()


