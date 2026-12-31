"""Offline integration tests. Advance the existing demo synchronously between acknowledgements."""
import asyncio
import json
from copy import deepcopy
import pytest
from fastapi.testclient import TestClient

from app.__main__ import create_robot
from app.engine import DemoEngine
from app.main import create_app
from app.trace import (Showcase, apply_event, new_trace, PICK, MOVE, PLACE, RETURN,
                       GIVE, GIVE_BASKET, DecisionAdapter)


@pytest.fixture
def engine(tmp_path):
    e = DemoEngine(tmp_path, create_robot())
    yield e
    e.close()


def start(e, name):
    async def begin():
        e.start(Showcase(scenario=name).demo(), scenario=name)
        e.worker.cancel()
    asyncio.run(begin())


def advance(e, until=None):
    for _ in range(60):
        if e.m["status"] != "RUNNING" or e.m["stage"] == until:
            return e.snapshot()
        e.tick()
    raise AssertionError("Demo did not stop")


def events(e):
    return [json.loads(r[0]) for r in e.db.execute("SELECT data FROM events ORDER BY seq")]


@pytest.mark.parametrize("name", ["A","B","C","D"])
def test_planning_and_feedback(engine, name):
    start(engine, name)
    n = {"A":2,"B":3,"C":1,"D":3}[name]
    s = advance(engine, "TASK_PLANNING")
    t = s["trace"]
    assert t["robot"] is None and t["phase"] == "PLANNING"
    assert t["intent"]["total"] == n
    assert t["decision"]["strategy"] == ("SINGLE_HANDOVER" if n==1 else "BASKET_HANDOVER")
    assert t["decision"]["reason"] == ("ONE_ITEM" if n==1 else "MULTIPLE_ITEMS")
    assert t["plan"]["cycle"] == ([PICK,MOVE,GIVE] if n==1 else [PICK,MOVE,PLACE,RETURN])
    assert t["plan"]["repeat"] == n
    assert t["plan"]["final"] == (None if n==1 else GIVE_BASKET)
    assert all(u["status"] == "PENDING" for u in s["units"])
    done = advance(engine)
    trace = done["trace"]
    history = events(engine)
    started = [e["payload"] for e in history if e["event_type"] == "ROBOT_ACTION_STARTED"]
    assert [a["action"] for a in started] == ([PICK,MOVE,GIVE] if n==1 else
                                               [PICK,MOVE,PLACE,RETURN]*n+[GIVE_BASKET])
    assert [a["step"] for a in started] == list(range(1,len(started)+1))
    assert done["delivered"] and done["completed"] == n
    assert trace["result"] == "MOCK_PASS" and trace["phase"] == "VERIFICATION"
    assert list(trace["stages"]) == ["PERCEPTION","UNDERSTANDING","DECISION","PLANNING",
                                     "EXECUTION","VERIFICATION"]
    assert all(m["task_id"] == t["task_id"] and m["turn_id"] == t["turn_id"]
               for m in done["conversation"]["messages"])
    assert all(e["mode"]=="MOCK" for e in history)
    assert not any("RESULT_VERIFIED" in json.dumps(e) for e in history)
    assert len(set(e["event_id"] for e in history)) == len(history)
    assert [e["sequence"] for e in history] == list(range(1,len(history)+1))
    assert all(e["task_id"] == trace["task_id"] and e["turn_id"] == trace["turn_id"]
               for e in history[1:])
    assert all(e["payload"]["status"] == "COMMAND_ACCEPTED" for e in history
               if e["event_type"]=="ROBOT_ACTION_FEEDBACK")
    if name in ("A","B"):
        user, reply = done["conversation"]["messages"]
        assert user["content"] == ("我要两个熊猫玩偶。" if name=="A" else
                                    "I want two panda toys and one rabbit toy.")
        assert reply["language"] == ("en-US" if name=="A" else "zh-CN")
        assert reply["content"] == next(e["payload"]["response_text"] for e in history
                                         if e["event_type"] == "TTS_STARTED")


def test_no_plan_on_parse_failure(engine):
    start(engine, "E")
    s = advance(engine)
    assert s["fault"] == "parse" and s["trace"]["stages"]["UNDERSTANDING"] == "FAILED"
    assert all(s["trace"][k] is None for k in ("intent","decision","plan","robot","result"))
    assert len(s["conversation"]["messages"]) == 1
    assert not s["units"]


def test_pick_failure(engine):
    start(engine, "F")
    s = advance(engine)
    t = s["trace"]
    assert t["robot"]["action"] == PICK and t["robot"]["status"] == "FAILED"
    assert s["completed"] == 0 and not s["delivered"] and not t["result"]
    assert t["checks"]["PICK"]["result"] == "FAILED"
    assert not any(e["event_type"]=="ROBOT_ACTION_COMPLETED" for e in events(engine))


def test_completed_motion_is_not_verification(engine):
    start(engine, "G")
    s = advance(engine)
    t = s["trace"]
    assert s["fault"] == "verify" and s["status"] == "FAILED"
    assert t["robot"]["status"] == "ACTION_COMPLETED"
    assert t["stages"]["VERIFICATION"] == t["result"] == "FAILED"
    assert not s["delivered"] and s["completed"] == 0
    assert s["units"][0]["status"] == "CHECK_FAILED"
    engine.manager.resume()
    final = advance(engine)
    assert final["delivered"] and final["completed"] == 1
    assert len([e for e in events(engine) if e["event_type"]=="ROBOT_ACTION_STARTED"])==3


def test_trace_projection_replay(engine):
    start(engine,"B")
    advance(engine)
    trace = new_trace(engine.m["order"], "B")
    rows = events(engine)
    for row in rows:
        apply_event(trace,row)
    assert trace == engine.snapshot()["trace"]
    original = deepcopy(trace)
    for row in reversed(rows):
        assert not apply_event(trace,row)
    for patch in [dict(mode="LIVE"),dict(task_id="other"),dict(turn_id="other")]:
        assert not apply_event(trace,dict(rows[-1],sequence=9999,**patch))
    assert original == trace


def test_piece_boundary(engine):
    start(engine,"D")
    advance(engine,"RETURNING_TO_PICKUP_POSITION")
    s = advance(engine,"PICKING_FROM_TRAY")
    assert s["trace"]["checks"] == {}
    assert [u["status"] for u in s["units"]] == ["IN_BASKET","RUNNING","PENDING"]
    assert s["trace"]["robot"]["tray_id"] == "TRAY_01"
    assert s["completed"]==1 and s["remaining"]==2


def test_large_plan_is_bounded():
    plan = DecisionAdapter.plan({"total_quantity":9007199254740991,
                                 "items":[dict(item_id="ITEM_01",quantity=9007199254740991)]})
    assert len(plan["cycle"]) == 4 and len(json.dumps(plan))<500


def test_tts_failed_and_no_task_link(tmp_path):
    with TestClient(create_app(tmp_path)) as c:
        url = "/api/v1/demo/conversation/events"
        c.post(url,json=dict(turn_id="T",message_id="u",status="FINAL",transcript="Hello"))
        reply = dict(turn_id="T",message_id="a",response_text="你好",output_language="zh-CN")
        c.post(url,json=dict(reply,tts_status="SPEAKING"))
        s = c.post(url,json=dict(reply,tts_status="FAILED")).json()
        assert s["status"] == "ERROR" and s["messages"][-1]["status"] == "FAILED"
        assert c.post(url,json=dict(reply,tts_status="COMPLETED")).json()==s
        snap = c.get("/api/v1/state/snapshot").json()
        assert snap["output_language"]["status"]=="ERROR" and not snap["trace"]


def test_restart_retains_frozen_fault(tmp_path):
    e = DemoEngine(tmp_path, create_robot())
    start(e,"G")
    s = advance(e)
    e.close()
    with TestClient(create_app(tmp_path)) as c:
        again = c.get("/api/v1/state/snapshot").json()
        for field in ("order","conversation","trace","units","fault","cursor","completed","remaining"):
            assert s[field] == again[field]
        assert c.post("/api/v1/demo/intelligence",json={"scenario":"A"}).status_code==409


def test_wall_clock_rollback_preserves_local_order():
    from datetime import datetime, timezone, timedelta
    from app.conversation import EventClock

    t = datetime.now(timezone.utc)
    values = iter([t, t-timedelta(seconds=1), t, t+timedelta(seconds=2)])
    clock = EventClock(lambda: next(values))
    assert clock() < clock() < clock() < clock()


def test_standalone_voice_cannot_change_active_plan(engine):
    from app.conversation import ASR

    start(engine, "B")
    advance(engine, "TASK_PLANNING")
    before = deepcopy(engine.snapshot())
    engine.observe(ASR(turn_id="unrelated", message_id="other", transcript="不相关",
                       detected_language="zh-CN", status="FINAL"))
    after = engine.snapshot()
    for k in ("order", "trace", "units", "stage", "completed", "remaining"):
        assert after[k] == before[k]
    assert events(engine)[-1]["task_id"] == ""
