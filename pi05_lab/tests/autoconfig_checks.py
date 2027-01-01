"""Run against real scans and real measured trials. No formal records are created."""
from pathlib import Path
import sqlite3,sys,json,math
from backend.api import Job,validate_job
from backend.core import db,rows,put,get,read,PRO,need,write
from backend.autoprobe import fixture,best
from backend.autoplan import build,hardware,budget_plan
from backend.worker import capacity

def test(folder):
    a=read(folder/'analysis.json')
    b=read(folder/'fixture.json')
    with db() as c:
        records=rows(c,'autoconfig',200)
        history=get(c,'versions','history-2')
        with sqlite3.connect(":memory:") as memory:c.backup(memory)
    assert a["kind"]=="history" and a['windows']['train']==152 and b['windows']['train']==30
    hw=hardware()
    assert len(hw['gpu'])==2 and all(x['free']>0 for x in hw['gpu'])
    assert hw['topology'] and hw['driver']
    f=fixture()
    put(memory,"versions",dict(f,quality=read(PRO/'fixture1/quality.json')))
    opts={}
    for mode,n in [('lora',1),('full',2)]:
        req=dict(mode=mode,fsdp=n,minutes=None,strategy='balanced')
        hist=build(history,a,hw,req,records,[])['options'][0]
        fixture_plan=build(f,b,hw,req,records,[])
        if not fixture_plan['options']:
            # Legacy fixture storage is on /data. Validate the recommended form separately
            # from the actual /data2 storage preflight used by future Studio datasets.
            assert mode=='full' and '空间' in str(fixture_plan['blocked'])
            size_plan=budget_plan(b,'balanced',None,n,n,mode,hist['timing'],hw['disks']['/data2/pi05-g1/studio-checkpoints'],True)
            opt=dict(hist,config=dict(hist['config'],**{k:size_plan[k] for k in ('steps','warmup','save','validation')},decay_steps=size_plan['steps']),plan=size_plan)
            print("Legacy disk blocked",fixture_plan['blocked'])
        else:opt=fixture_plan['options'][0]
        assert hist['config']['steps']!=opt['config']['steps']
        cfg=Job(name="check",dataset=f['id'],**opt['config']).model_dump()
        validated=validate_job(memory,cfg.copy())
        assert cfg['warmup']<cfg['steps'] and cfg['batch']%n==0
        if mode=='lora':capacity(validated,hw['gpu'])
        capacity(dict(validated,studio=True),hw['gpu'])
        for bad in (dict(warmup=cfg['steps']),dict(batch=cfg['batch']*2),dict(dataset='history-2')):
            try:validate_job(memory,dict(cfg,**bad))
            except ValueError:pass
            else:raise AssertionError(bad)
        measured=next(x for x in records if x['kind']=='probe' and x['request']['mode']==mode and x['request']['fsdp']==n and x['request']['dataset']=='fixture1' and x['status']=='completed')
        assert best(measured['trials'])['safe']
        assert len(measured['trials'])>=2
        for t in measured['trials']:
            assert t['status']=='pass' and len(t['loss'])==7 and t['changed'] and t['bytes']>0
            assert all(math.isfinite(y) for y in t['loss']+t['grad_norm'])
            if mode=='full':assert t['sharded']
        assert opt['config']['batch']==n
        opts[mode]=dict(test=opt,history=hist)
        print('PASS',mode,'form and limits, steps by loader size',cfg['steps'],hist['config']['steps'])
    m=opts['full']['history']['timing']
    plans=[budget_plan(a,'quality',t,2,2,'full',m,hw['disks']['/data2/pi05-g1/studio-checkpoints'],True) for t in [1,6,15,60,None]]
    assert not plans[0]['feasible'] and plans[1]['steps']<plans[2]['steps'] and plans[1]['seconds']<=360 and plans[2]['count']<plans[3]['count']
    assert all(x['steps']>x['warmup'] for x in plans)
    print('PASS full budgets',[(x['steps'],round(x['seconds']),x['feasible']) for x in plans])
    for strategy in ('fast','balanced','quality'):
        x=build(history,a,hw,dict(strategy=strategy,mode='auto',fsdp=0,minutes=None),records,[])
        assert x['options']
        print(strategy,[v['config']['steps'] for v in x['options']])
    write(folder/'tested.json',dict(opts=opts,budgets=plans))
    memory.close()

if __name__=='__main__':test(Path(sys.argv[1]))
