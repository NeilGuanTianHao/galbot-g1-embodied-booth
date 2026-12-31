"""Regression tests for the mock speech boundary, persistence and task isolation."""
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.mock_conversation import playback
from app.conversation import new_session, ConversationManager

ROOT = "/api/v1"
INJECT = ROOT + "/demo/conversation/events"
SNAP = ROOT + "/state/snapshot"
USER = dict(turn_id="t1", message_id="u1", transcript="  需要 two 只熊猫。\n谢谢！  ",
            detected_language="zh-CN", status="FINAL")
REPLY = dict(turn_id="t1", message_id="r1", response_text="Certainly!  Two pandas.",
             output_language="en-US", tts_status="READY")


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path)) as c:
        yield c


def send(client, data):
    response = client.post(INJECT, json=data)
    assert response.status_code == 200, response.text
    return response.json()


def test_partial_final_and_ws(client):
    with client.websocket_connect("/ws/v1/events") as ws:
        result = send(client, dict(USER, status="PARTIAL", transcript="需要"))
        message, status = ws.receive_json(), ws.receive_json()
        assert message["event_type"] == "CONVERSATION_MESSAGE_UPDATED"
        assert message["source"] == status["source"] == "mock"
        assert message["payload"]["message"] == result["messages"][0]
        assert status["event_type"] == "CONVERSATION_STATUS_UPDATED"
        assert status["payload"]["status"] == "TRANSCRIBING"
        assert result["messages"][0]["status"] == "PARTIAL"
    final = send(client, USER)
    assert final["status"] == "THINKING"
    assert len(final["messages"]) == 1
    assert final["messages"][0]["content"] == USER["transcript"]
    assert send(client, dict(USER, status="PARTIAL")) == final
    assert send(client, dict(USER, transcript="tamper")) == final


def test_tts_exact_and_no_regression(client):
    send(client, USER)
    for phase, status in [("READY", "GENERATING_RESPONSE"), ("SPEAKING", "SPEAKING"),
                          ("COMPLETED", "IDLE")]:
        s = send(client, dict(REPLY, tts_status=phase))
        assert len(s["messages"]) == 2 and s["status"] == status
        assert s["messages"][1]["status"] == phase
        assert s["messages"][1]["content"] == REPLY["response_text"]
        assert all(m["mock"] and m["turn_id"] == "t1" for m in s["messages"])
    assert send(client, REPLY) == s
    assert client.post(INJECT, json=dict(REPLY, response_text="Changed")).status_code == 409
    assert client.get(SNAP).json()["conversation"] == s


@pytest.mark.parametrize("invalid", [
    dict(USER, transcript="  "), dict(USER, reasoning="x"), dict(USER, timestamp="invalid"),
    dict(REPLY, response_text=None), {k: v for k, v in REPLY.items() if k != "response_text"},
    dict(status="THINKING", content="x"),
])
def test_reject_invalid_or_private_fields(client, invalid):
    assert client.post(INJECT, json=invalid).status_code == 422
    assert not client.get(SNAP).json()["conversation"]["messages"]


def test_identity_and_time(client):
    assert client.post(INJECT, json=REPLY).status_code == 409
    send(client, dict(USER, timestamp="2026-01-01T12:00:00+08:00"))
    send(client, dict(REPLY, timestamp="2026-01-01T04:00:01Z"))
    for invalid in [dict(USER, turn_id="wrong"), dict(USER, message_id="wrong"),
                    dict(REPLY, message_id="u1")]:
        assert client.post(INJECT, json=invalid).status_code == 409
    s = send(client, dict(USER, turn_id="older", message_id="u0", detected_language="fr-FR",
                          timestamp="2026-01-01T03:59:00Z"))
    assert [m["message_id"] for m in s["messages"]] == ["u0", "u1", "r1"]
    assert s["status"] == "GENERATING_RESPONSE"
    assert client.get(SNAP).json()["input_language"]["code"] == "zh-CN"


def test_event_replay_persistence_and_reset(tmp_path):
    with TestClient(create_app(tmp_path)) as c:
        send(c, dict(status="LISTENING", event_id="old"))
        send(c, USER)
        original = send(c, dict(REPLY, tts_status="COMPLETED"))
    with TestClient(create_app(tmp_path)) as c:
        start = c.get(SNAP).json()
        assert start["conversation"] == original
        assert send(c, dict(status="LISTENING", event_id="old")) == original
        assert send(c, USER) == original
        assert c.get(SNAP).json()["sequence"] == start["sequence"]
        c.post(ROOT + "/demo/reset")
        reset = c.get(SNAP).json()["conversation"]
        assert reset["session_id"] != original["session_id"] and not reset["messages"]


def test_order_not_touched(client):
    client.post(ROOT + "/demo/scenarios/multi", json={"interval": 30})
    before = client.get(SNAP).json()
    history = client.get(ROOT + "/orders/history").json()
    send(client, dict(USER, detected_language="ZH-cn"))
    send(client, REPLY)
    send(client, dict(status="ERROR"))
    after = client.get(SNAP).json()
    assert after["conversation"]["status"] == "ERROR"
    assert after["conversation"]["messages"][0]["language"] == "zh-CN"
    assert client.get(ROOT + "/orders/history").json() == history
    for key in before.keys() - {"conversation", "sequence", "input_language", "output_language"}:
        assert before[key] == after[key], key


@pytest.mark.parametrize("scenario", list("ABCDEFGHI"))
def test_mock_scenarios(scenario):
    manager = ConversationManager(new_session())
    for event in playback(scenario):
        if event:
            manager.apply(event)
    result = manager.snapshot()
    assert result["status"] == ("ERROR" if scenario == "I" else "IDLE")
    assert len(result["messages"]) == {"E": 6, "I": 0}.get(scenario, 2)
    assert all(m["mock"] and m["status"] in {"FINAL", "COMPLETED"} for m in result["messages"])


def test_passive_adapter_uses_only_upstream_text(tmp_path):
    from app.conversation import ASR, TTS, SpeechFeed

    async def fixture():
        yield ASR(**USER)
        yield TTS(**REPLY)
        yield TTS(**dict(REPLY, tts_status="SPEAKING"))
        yield TTS(**dict(REPLY, tts_status="COMPLETED"))

    with TestClient(create_app(tmp_path, speech_feed=SpeechFeed(fixture()))) as c:
        conversation = c.get(SNAP).json()["conversation"]
        assert [m["content"] for m in conversation["messages"]] == [
            USER["transcript"], REPLY["response_text"]]
        assert conversation["mock"] and conversation["status"] == "IDLE"
        assert c.post(INJECT, json=USER).status_code == 409
        assert c.post(ROOT + "/demo/conversation/play", json={"scenario": "A"}).status_code == 409


def test_adapter_disconnect_does_not_invent_reply(tmp_path):
    from app.conversation import ASR, SpeechFeed

    async def interrupted():
        yield ASR(**USER)
        raise ConnectionError

    with TestClient(create_app(tmp_path, speech_feed=SpeechFeed(interrupted()))) as c:
        conversation = c.get(SNAP).json()["conversation"]
        assert conversation["status"] == "ERROR"
        assert [m["content"] for m in conversation["messages"]] == [USER["transcript"]]
