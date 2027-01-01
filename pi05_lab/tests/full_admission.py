"""Verify Web admission using real profiles and an isolated copy of the lab DB."""
import os, sqlite3, tempfile
from pathlib import Path
from fastapi.testclient import TestClient

def main():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ['LAB_DATA']=tmp
        root=Path(tmp)
        (root/'database').mkdir()
        with sqlite3.connect("file:/data/pi05-g1/database/lab.sqlite?mode=ro",uri=True) as source:
            with sqlite3.connect(root/'database/lab.sqlite') as dst:
                source.backup(dst)
        from backend.api import app,capability
        from backend.core import DB
        assert DB.parent.parent==root
        client=TestClient(app,headers={"X-PI05":"1"})
        for n in (1,2):
            profile=capability()['full'+str(n)]
            assert profile["status"]=="PASS" and profile["ema"]
            cfg=dict(name="admission",mode="full",dataset="fixture1",steps=2,
                save=2,validation=2,gpus=list(range(n)),fsdp=n,batch=n,seed=42,lr=.000025,warmup=1000)
            for kind,url in [('create','jobs'),('resume','jobs/'+profile['jobs'][0]+'/resume?step=2&steps=3')]:
                r=client.post('/api/v1/'+url,json=cfg if kind=='create' else None)
                assert r.status_code==200,r.text
                draft=r.json()
                assert draft['status']=='draft' and draft["config"]["mode"]=='full'
                assert 'qualification_dir' not in draft['config']
                r=client.post('/api/v1/jobs/'+draft['id']+'/start')
                assert r.status_code==200 and r.json()['status']=='queued',r.text
                print('PASS full',n,kind,'queued on isolated database')
            r=client.post('/api/v1/jobs',json={**cfg,'batch':2*n})
            assert r.status_code==422,r.text
            print('PASS full',n,'reject excessive batch')
if __name__=='__main__':
    main()
