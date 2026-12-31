from uuid import uuid4
from fastapi.testclient import TestClient
from app.main import create_app
from app.halo import parse
import pytest

@pytest.mark.parametrize("text,expected",[
    ("小盖帮我拿一个蓝色小牛和一个黄色小鸡",["blue cow","yellow chick"]),
    ("Bring me two red tigers and a blue cow",["red tiger","red tiger","blue cow"]),
    ("取消一个蓝色小牛",[]),("不要一个蓝色小牛",[]),("六个黄色小鸡",[]),
    ("小盖 SIL我拿一个蓝色小牛",[]),("一个黄色小鸡还是一个红色老虎",[]),
    ("一个蓝色小牛和",[]),("小盖帮我拿一个蓝色小牛 SIL和一个黄色小鸡",["blue cow","yellow chick"])])
def test_parser(text,expected):
    assert parse(text)==expected

def test_halo(tmp_path):
    base="/api/v1/halo"
    data=dict(id=str(uuid4()),text="一个蓝色小牛",source="mock")
    with TestClient(create_app(tmp_path)) as c:
        assert not c.get(base).json()["auto"]
        def submit():return c.post(base+"/turn",json=data).json()
        d=submit()
        assert d["status"]=="pending" and d==submit()
        assert c.post(base+"/"+data["id"]+"/cancel").json()["status"]=="cancelled"
        assert c.post(base+"/"+data["id"]+"/confirm").json()["status"]=="cancelled"
        c.post(base+"/mode?auto=true")
        data.update(id=str(uuid4()))
        d=submit()
        assert d["status"]=="complete" and len(d["results"])==2 and d==submit()
        data.update(id=str(uuid4()),source="live")
        assert submit()["status"]=="pending"
    with TestClient(create_app(tmp_path)) as c:
        assert c.get(base).json()["turn"]["id"]==data["id"]
        assert not c.get(base).json()["auto"]

def test_offline(tmp_path,monkeypatch):
    from fastapi import HTTPException
    async def offline(*args,**kwargs):raise HTTPException(503)
    monkeypatch.setattr("app.halo.remote",offline)
    with TestClient(create_app(tmp_path)) as c:
        key=str(uuid4())
        base="/api/v1/halo"
        c.post(base+"/turn",json=dict(id=key,text="一个蓝色小牛"))
        d=c.post(base+"/"+key+"/confirm").json()
        assert d["status"]=="failed" and not d["results"]
