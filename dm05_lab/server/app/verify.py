"""Run inside dm05-lab. No training, writes to a temporary directory only."""
import tempfile
from pathlib import Path
from unittest.mock import patch
import api
from fastapi.testclient import TestClient
import numpy as np
import io,tarfile

with tempfile.TemporaryDirectory() as tmp, patch.object(api,'R',Path(tmp)):
    cli=TestClient(api.app,base_url="http://127.0.0.1:7875")
    cli.headers['X-DM05']='1'
    ds=cli.get('/api/v1/datasets').json()
    for d in ds:
        key=d['id']
        _,eps,p=api.dataset(key)
        for i in [0,len(eps)-1]:
            assert all(api.rgb(p,i,eps[i]['length']-1,k).size==(224,224) for k in range(3))
        print(key,d['train'],d['validation'],d['test'])
    key=ds[0]['id']
    d,eps,p=api.dataset(key)
    train=[i for i,e in enumerate(eps) if e['split']=='train']
    vi=next(i for i,e in enumerate(eps) if e['split']=='validation')
    def put(i,score):
        return cli.put(f'/api/v1/datasets/{key}/scores/{i}',json={'score':score})
    assert put(vi,.8).status_code==400
    assert put(train[0],1.1).status_code==422
    assert put(train[0],1).is_success
    conf=dict(name='isolated',dataset=key,reward='manual')
    assert cli.post('/api/v1/jobs',json=conf).status_code==400
    assert put(train[1],.1).is_success
    j=cli.post('/api/v1/jobs',json=conf).json()
    put(train[0],None)
    assert api.job(j['id'])['scores'][str(train[0])]==1
    for mode in ['off','manual','return','advantage']:
        _,_,keys,w,val,_=api.prepare(d,eps,p,dict(j['config'],reward=mode),j['scores'])
        assert np.isclose(w.sum(),1) and all(i in train and t+50<=eps[i]['length'] for i,t in keys)
        assert all(eps[i]['split']=='validation' for i in val)
        if mode=='manual':assert {i for ((i,_),v) in zip(keys,w) if v>0}==set(train[:2])
        print(mode,len(keys),round(1/(w@w)))
    with patch.object(api,'system',return_value=dict(stale=False,busy=['jobs'],gpu=[dict(id=0,busy=True,used=66000)],freeGB=500)),patch.object(api.subprocess,'Popen',side_effect=AssertionError('blocked job started')):
        res=cli.post('/api/v1/jobs/'+j['id']+'/start')
        assert res.status_code==400 and 'GPU' in res.text
    r=api.folder(j['id'])/'step-1'
    r.mkdir()
    for name in ['resume.pt','complete.json','test.txt']:(r/name).write_text('{}')
    res=cli.get('/api/v1/models/'+j['id']+'/1/download')
    with tarfile.open(fileobj=io.BytesIO(res.content)) as f:
        assert 'step-1/test.txt' in f.getnames() and 'step-1/resume.pt' not in f.getnames()
    print('PASS')
