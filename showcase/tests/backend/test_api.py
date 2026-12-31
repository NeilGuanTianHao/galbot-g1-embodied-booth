import io
import time

import pytest
from PIL import Image
from fastapi.testclient import TestClient
from app.main import create_app

V="/api/v1"


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path)) as c:
        yield c


def test_mode(client,monkeypatch,tmp_path):
    monkeypatch.setenv("ROBOT_MODE","other")
    with pytest.raises(ValueError):
        create_app(tmp_path)
    for path in ["reset","stop","resume","scenarios/single","scenarios/multi"]:
        assert client.post(V+"/demo/"+path).status_code==403


def test_origin(client):
    assert client.post(V+"/demo/reset",headers={"origin":"https://example.com"}).status_code==403
    assert client.get(V+"/health",headers={"host":"example.com"}).status_code==400


def test_validation(client):
    def submit(lines):
        return client.post(V+"/demo/orders",json={"items":lines}).status_code
    assert submit([])==422
    assert submit([{"item_id":"ITEM_04","quantity":1}])==422
    product=dict(name_en="Test",name_zh="测试",enabled=False)
    path=V+"/config/items/ITEM_01"
    assert client.put(path,json={**product,"tray_id":"TRAY_03"}).status_code==422
    assert client.put(path,json=product).status_code==200
    assert submit([{"item_id":"ITEM_01","quantity":1}])==422
    assert client.get(V+"/orders/current").json() is None


def test_upload(client):
    def send(raw):
        return client.post(V+"/config/items/ITEM_02/image",files={"file":("a.png",raw,"image/png")})
    assert send(b"bad").status_code==422
    assert send(b"x"*(3*1024**2+1)).status_code==413
    buf=io.BytesIO()
    Image.new("RGB",(12,12)).save(buf,"PNG")
    response=send(buf.getvalue())
    assert response.status_code==200
    assert client.get(response.json()["image"]).headers["content-type"]=="image/png"


def test_camera_privacy_and_persistence(tmp_path):
    path=V+"/config/cameras/left_arm"
    with TestClient(create_app(tmp_path)) as c:
        assert all(not cam["endpoint"] for cam in c.get(V+"/config/cameras").json())
        assert "private" not in c.put(path,json={"endpoint":"private","protocol":"Other"}).text
        assert c.post(path+"/select").status_code==200
        c.post(V+"/demo/scenarios/single")
        n=c.get(V+"/state/snapshot").json()["sequence"]
    with TestClient(create_app(tmp_path)) as c:
        s=c.get(V+"/state/snapshot").json()
        assert s["stage"]=="CONNECTION_LOST" and s["camera"]=="left_arm" and s["sequence"]>n
        assert s["cameras"][1]["configured"] and "private" not in str(s)
        assert "private" not in c.get(V+"/events").text


def test_stream(client):
    with client.websocket_connect("/ws/v1/events?role=display") as ws:
        e=ws.receive_json()
        assert e["event_type"]=="DISPLAY_CONNECTED"
        assert client.post(V+"/demo/scenarios/multi").status_code==200
        second=ws.receive_json()
        assert second["source"]=="mock" and second["sequence"]>e["sequence"]
        assert client.post(V+"/demo/scenarios/multi").status_code==409
        client.post(V+"/demo/stop")
        client.post(V+"/demo/reset")
        assert client.get(V+"/orders/history").json()[0]["status"]=="CANCELLED"
        events=client.get(V+"/events").json()
        assert len({row["event_id"] for row in events})==len(events)
        assert client.get(V+"/events?before="+str(second["sequence"])).json()[0]==e


def test_camera_does_not_block_task(client):
    client.post(V+"/demo/scenarios/single",json={"interval":0.1,"failure":"camera"})
    for _ in range(60):
        state=client.get(V+"/state/snapshot").json()
        if state["delivered"]:
            break
        time.sleep(.05)
    assert state["delivered"] and state["cameras"][0]["status"]=="OFFLINE"
    client.post(V+"/demo/reset")
    assert client.get(V+"/config/cameras").json()[0]["status"]=="NOT_CONFIGURED"
