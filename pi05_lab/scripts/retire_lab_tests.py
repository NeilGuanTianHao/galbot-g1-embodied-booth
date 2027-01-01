"""Move only the identified first-generation test records within the same SQLite transaction.
No changes to raw files, review history, weights, logs or artifact directories.
"""
import sys
from backend.core import bootstrap, db, rows, get, event, need, TABLES

fixtures={'fixture1','studio-fixture-v11'}
uploads={'da2b1d14c2874546931fbec70b46bbe7':'browser-check',
         'f83c2193fbf24f0fb4afc60713f36246':'software-fixture.zip',
         '4185f65924c742e786fb74d60df951c7':'unsafe.zip',
         'e97681361edb4377afcdca997d8d8a67':'bad-sha.json'}

def select(c):
    out={}
    for key,name in uploads.items():
        x=get(c,'uploads',key)
        need(x['name']==name and x['status'] in ('cancelled','published'),'upload mismatch')
    out['uploads']=set(uploads)
    versions=rows(c,'versions',-1)
    out['versions']={v['id'] for v in versions if v['id'] in uploads or v['id'] in fixtures and v['kind']=='fixture'}
    need(out['versions']==fixtures|set(list(uploads)[:2]),'version mismatch')
    out['datasets']={v.get('dataset',v['id']) for v in versions if v['id'] in out['versions']}-{v.get('dataset',v['id']) for v in versions if v['id'] not in out['versions']}
    for t in ['jobs','experiments']:
        a=rows(c,t,-1)
        need(not any(x['status'] in ('queued','starting','running','stopping') for x in a),'active job')
        out[t]={x['id'] for x in a if x['config'].get('fixture') is True and x['config']['dataset'] in fixtures}
        need(len(out[t])==23 and out[t]==out['jobs'],'job set changed')
    for t in ['checkpoints','models']:
        out[t]={x['id'] for x in rows(c,t,-1) if x.get('fixture') is True and x.get('job') in out['jobs']}
        need(len(out[t])==20 and 'base' not in out[t],'model set changed')
    out['exports']={x['id'] for x in rows(c,'exports',-1) if x['model'] in out['models']}
    out['metrics']={x['id'] for x in rows(c,'metrics',-1) if x['job'] in out['jobs']}
    targets={'train':out['jobs'],'export':out['exports'],'publish':out['uploads'],'convert':out['versions']}
    out['tasks']={x['id'] for x in rows(c,'tasks',-1) if x['ref'] in targets.get(x['kind'],set()) and x['status'] in ('failed','done','interrupted','cancelled')}
    return out

if __name__=='__main__':
    bootstrap()
    with db(True) as c:
        if sys.argv[1:]==['--restore']:
            for t, in c.execute('select distinct tab from retired_fixture').fetchall():
                need(t in TABLES,'archive table')
                c.execute(f'insert into {t} select id,created,doc from retired_fixture where tab=?',(t,))
                c.execute('delete from retired_fixture where tab=?',(t,))
            event(c,'已恢复测试记录')
        else:
            out=select(c)
            print({t:len(ids) for t,ids in out.items()})
            if sys.argv[1:]==['--archive']:
                for t,ids in out.items():
                    for key in ids:
                        n=c.execute(f'insert into retired_fixture select ?,id,created,doc from {t} where id=?',(t,key)).rowcount
                        need(n==1 and c.execute(f'delete from {t} where id=?',(key,)).rowcount==1,'archive failure')
                event(c,'已归档测试专用任务、版本与模型，原件和审核历史保留')
        need(c.execute('pragma quick_check').fetchone()==('ok',),'database verification')
