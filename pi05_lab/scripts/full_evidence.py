"""Inspect two actual Worker runs. Never promote an unverified Full profile."""
import argparse, json, math
from backend.core import P, EX, db, get, read, write, need

def check(first,second):
    docs=[]
    for i, start, end in [(first,0,2),(second,2,3)]:
        with db() as c:
            job=get(c,'jobs',i)
            model=get(c,'checkpoints',i+'-'+str(end))
        cfg=job['config']
        n=cfg['fsdp']
        d=EX/i
        meta=read(d/'metadata.json')
        log=(d/'train.log').read_text()
        need(job['status']=='completed' and cfg==read(d/'config.json'),'job not complete or config mismatch')
        need(cfg['mode']=='full' and cfg['fixture'] and cfg['dataset']=='fixture1' and n==cfg['batch']==len(cfg['gpus']),'unexpected mode')
        need(meta['total']==meta['trainable']==3353433872 and sum(meta['trainable_leaves'].values())==meta['total'],'frozen parameters')
        need(meta['changed'] and all('lora' not in k.lower() for k in meta['trainable_leaves']),'no verified update or LoRA')
        need(len(meta['peak_bytes'])==n and all(x and x>0 for x in meta['peak_bytes']) and bool(meta['sharded'])==(n==2),'sharding mismatch')
        need(meta['start_step']==start and meta['end_step']==end and f'FINISHED {end}' in log,'step mismatch')
        if start:
            need(cfg.get('resume')==dict(job=first,step=2) and 'RESTORED 2' in log,'resume not proven')
            need(all(cfg[k]==initial[k] for k in ('gpus','fsdp','batch','lr','warmup','seed','contract','ema')),'configuration drift')
        else:
            initial=cfg
            need(not cfg.get('resume'),'not an initial run')
        m=[json.loads(x) for x in (d/'metrics.jsonl').read_text().splitlines()]
        need([v['step'] for v in m]==list(range(start+1,end+1)) and all(math.isfinite(v[k]) for v in m for k in ('loss','lr','grad_norm','param_norm','seconds')),'metrics')
        need(all(math.isfinite(m[-1][k]) for k in ('validation_loss','action_mae')) and read(d/'evaluation'/f'{end}.json')['episodes'],'validation')
        path=d/'checkpoints'/str(end)
        need(model['path']==str(path) and model['mode']=='full' and model['fixture'] and read(path/'_CHECKPOINT_METADATA')['commit_timestamp_nsecs'],'commit')
        for part in ['params','train_state']:
            need((path/part/'manifest.ocdbt').stat().st_size>0 and read(path/part/'_METADATA'),'missing '+part)
        need(any((path/'assets').rglob('norm_stats.json')),'normalization')
        docs.append(dict(job=i,step=end,started=job['started'],ended=job['ended'],changed=meta['changed'],sharded=len(meta['sharded']),peak_bytes=meta['peak_bytes'],metrics=m,checkpoint=str(path.resolve()),size=sum(f.stat().st_size for f in path.rglob('*') if f.is_file())))
    return dict(status='PASS',fixture=True,batch=n,trainable=meta['trainable'],sharded=len(meta['sharded']),jobs=[first,second],ema=cfg['ema'],peak_source=meta.get('peak_source','JAX peak_bytes_in_use'),peak_bytes=[max(x) for x in zip(*(v['peak_bytes'] for v in docs))]),docs

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('first')
    parser.add_argument('second')
    parser.add_argument('--publish',action='store_true')
    args=parser.parse_args()
    profile,runs=check(args.first,args.second)
    print(json.dumps(dict(profile=profile,runs=runs),indent=2,allow_nan=False))
    if args.publish:
        f=P/'reports/capabilities.json'
        data=read(f)
        data['full'+str(profile['batch'])]=profile
        write(f,data)
