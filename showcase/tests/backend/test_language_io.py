import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

ROOT = "/api/v1"
UPDATE = ROOT + "/demo/language-io"
SNAP = ROOT + "/state/snapshot"


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        yield client


def change(client, **data):
    response = client.post(UPDATE, json=data)
    assert response.status_code == 200
    return response.json()


def test_missing_defaults_and_legacy_db(tmp_path):
    with TestClient(create_app(tmp_path)) as c:
        original = c.get(SNAP).json()
    with sqlite3.connect(tmp_path / "missions.sqlite3") as db:
        state = json.loads(db.execute("SELECT data FROM state").fetchone()[0])
        state.pop("language_io")
        db.execute("UPDATE state SET data=?", (json.dumps(state),))
    with TestClient(create_app(tmp_path)) as c:
        recovered = c.get(SNAP).json()
        assert recovered["input_language"] == dict(code=None, status="NOT_CONFIGURED", source="asr")
        assert recovered["output_language"] == dict(code=None, status="NOT_CONFIGURED", source="tts")
        assert recovered["items"] == original["items"]
        assert recovered["sequence"] > original["sequence"]


@pytest.mark.parametrize("input_code", ["zh-CN", "en-US"])
@pytest.mark.parametrize("output_code", ["zh-CN", "en-US"])
def test_pairs(client, input_code, output_code):
    state = change(client, detected_language=dict(status="IDENTIFIED", code=input_code),
                   output_language=dict(status="SPEAKING", code=output_code))
    assert state["input_language"]["code"] == input_code
    assert state["output_language"]["code"] == output_code
    assert state["audio"] == "NOT_CONFIGURED" and state["mode"] == "mock"


def test_non_language_state_untouched(client):
    client.post(ROOT + "/demo/scenarios/multi", json={"interval": 30})
    before = client.get(SNAP).json()
    history = client.get(ROOT + "/orders/history").json()
    with client.websocket_connect("/ws/v1/events") as ws:
        first = change(client, detected_language={"code": "ZH-cn", "status": "IDENTIFIED"})
        event = ws.receive_json()
        assert event["source"] == "mock" and event["event_type"] == "LANGUAGE_IO_UPDATED"
        assert event["payload"] == {"input_language": first["input_language"]}
        assert first["input_language"]["code"] == "zh-CN"
        assert first["output_language"] == before["output_language"]
        second = change(client, output_language={"code": "en-GB", "status": "SPEAKING"})
        assert ws.receive_json()["payload"] == {"output_language": second["output_language"]}
        assert second["input_language"] == first["input_language"]
    assert client.get(ROOT + "/orders/history").json() == history
    for key in before.keys() - {"sequence", "input_language", "output_language"}:
        assert before[key] == second[key], key
    assert second["sequence"] == before["sequence"] + 2


def test_channel_reset_unknown_and_restart(tmp_path):
    with TestClient(create_app(tmp_path)) as c:
        change(c, input_language={"code": "fr-FR", "status": "IDENTIFIED"},
               output_language={"code": "ja-JP", "status": "COMPLETED"})
        change(c, output_language={"code": "es-ES", "status": "SPEAKING"})
    with TestClient(create_app(tmp_path)) as c:
        state = c.get(SNAP).json()
        assert state["input_language"]["code"] == "fr-FR"
        assert state["output_language"] == dict(code=None, status="UNKNOWN", source="tts")
        changed = change(c, input_language={"code": "ko-KR", "status": "ERROR"})
        assert changed["input_language"]["code"] is None
        assert changed["output_language"] == state["output_language"]
        clean = c.post(ROOT + "/demo/reset").json()
        assert clean["input_language"]["status"] == clean["output_language"]["status"] == "NOT_CONFIGURED"


@pytest.mark.parametrize("patch", [
    {}, {"detected_language": None}, {"text": "hello"},
    {"output_language": {"status": "IDENTIFIED"}},
    {"input_language": {"status": "SPEAKING"}},
    {"detected_language": {"status": "DETECTING", "source": "tts"}},
    {"output_language": {"status": "SPEAKING", "code": "en_US"}},
    {"detected_language": {"status": "ERROR"}, "input_language": {"status": "DETECTING"}},
])
def test_invalid_updates_atomic(client, patch):
    before = client.get(SNAP).json()
    assert client.post(UPDATE, json=patch).status_code == 422
    assert client.get(SNAP).json() == before


def test_guard(client, monkeypatch):
    monkeypatch.setenv("ROBOT_MODE", "other")
    assert client.post(UPDATE, json={"output_language": {"status": "PREPARING"}}).status_code == 403
