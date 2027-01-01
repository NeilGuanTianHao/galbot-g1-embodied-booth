"""Offline unit tests. No SDK connection, hardware or model required."""
import json
from pathlib import Path
import importlib.util
import time
from types import SimpleNamespace
import pytest
from backend import core,runtime,shadow_worker,access
spec=importlib.util.spec_from_file_location("observer",Path(__file__).resolve().parents[1]/"scripts/g1_observe.py")
bridge=importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)

def test_clock():
    ts=123000000000
    cams=dict(base={ts:0},left={ts+20_000_000:0},right={ts-3000:0})
    assert bridge.align(cams,{ts+12_000_000:0},0)[2:]==(20,12)
    assert bridge.align(cams,{ts:0},ts) is None
    assert bridge.align(cams,{ts+12_000_001:0},0) is None
    cams['left']={ts-20_000_001:0}
    assert bridge.align(cams,{ts:0},0) is None

def test_deadman(tmp_path,monkeypatch):
    monkeypatch.setattr(bridge,'ROOT',tmp_path)
    i=core.uid()
    (tmp_path/i).mkdir()
    def expired(t):
        core.write(tmp_path/'lease.json',dict(id=i,time=t))
        return bridge.lease()
    assert not expired(time.time()-4)
    assert not expired(time.time()+10)
    assert expired(time.time())==i
    (tmp_path/i/'stop').touch()
    assert not bridge.lease()

def test_no_commands():
    args=dict(gpu=0,duration=10,step=12788,readonly=True)
    with pytest.raises(ValueError):runtime.Spec(**args,control=True)
    for key,value in [('gpu',-1),('gpu',True),('duration',181),('duration',0),('readonly',1)]:
        with pytest.raises(ValueError):runtime.Spec(**{**args,key:value})
    with pytest.raises(ValueError):runtime.create(runtime.Spec(**dict(args,readonly=False)),None)
    with pytest.raises(ValueError):runtime.create(runtime.Spec(**dict(args,step=123)),None)
    assert not any('command' in route.path for route in runtime.router.routes)

def test_gpu_exclusion(tmp_path,monkeypatch):
    monkeypatch.setattr(core,'DB',tmp_path/'db')
    core.init()
    core.init()
    with core.db(True) as c:
        for state in core.SHADOW_LIVE:
            core.put(c,'runtime',dict(id='a',status=state))
            for kind in ['train','autoconfig']:
                with pytest.raises(ValueError):core.queue(c,kind,'b')
        core.put(c,'runtime',dict(id='a',status='completed'))
        core.queue(c,'train','b')
    with core.db() as c:assert len(core.rows(c,'tasks'))==1

def test_roles(tmp_path,monkeypatch):
    monkeypatch.setattr(core,'DB',tmp_path/'db')
    for role in ('admin','trainer','reviewer','guest','viewer'):
        monkeypatch.setattr(access,'identity',lambda *args:dict(role=role))
        for method in ('GET','POST'):
            req=SimpleNamespace(url=SimpleNamespace(path='/api/v1/runtime/x/frames/1'),method=method,state=SimpleNamespace())
            assert access.allowed(req)==(role in ('admin','trainer'))

def test_mapping_fixture():
    def frame(i):return dict(joint_ns=i*100_000_000,state=[0]*7+[i*.01])
    frames=[frame(i) for i in range(1,10)]
    raw='timestamp_ns,position\n'+''.join(f'{i*100_000_000},{i*10}\n' for i in range(1,10))
    p=runtime.pair(frames,raw)
    assert p['consistent'] and not p['applied'] and abs(p['slope']-1)<1e-6
    with pytest.raises(ValueError):runtime.pair([frame(1)]*9,raw)
    with pytest.raises(ValueError):runtime.pair(frames,raw.replace(',10\n',',NaN\n'))
    with pytest.raises(ValueError):runtime.pair(frames,raw.replace('00000000,','40000000,'))
    assert not runtime.pair(frames,raw.replace(',40\n',',56\n'))['consistent']

def test_offsets(tmp_path):
    with (tmp_path/'predictions.jsonl').open('w') as f:
        for k in [1,12,500]:
            row=dict(frame=k,inference_ms=10,age_ms=13,action=[[0]*8],first_rad=0,
                     sim=dict(speed=0,contacts=[],angles=0),grip_out=0,ood=[])
            print(json.dumps(row),file=f)
        f.write('{"frame":')
    assert shadow_worker.summary(tmp_path)['predictions']==3
    with (tmp_path/'predictions.jsonl').open('rb') as f:
        for n,offset in shadow_worker.records(tmp_path/'index.jsonl'):
            f.seek(offset)
            assert json.loads(f.readline())['frame']==n
