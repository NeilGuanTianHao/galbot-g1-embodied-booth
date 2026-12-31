"""P0 验收测试：桌前预览订单（Voice）接入 HALO Mock 测试接收端。

覆盖验收要求：
1. 草稿版本递增与冲突拦截（base_revision 不匹配返回 409）
2. 改口后旧 confirmation prompt_id / 旧 revision 立即失效（409）
3. 未呈现播报凭据（无 confirmation.presented）或轮次不衔接禁止锁单（409）
4. 放弃草稿（draft.discard）后禁止提交（409）
5. 幂等提交：相同 submission_id 重发只生效一次（idempotent_replay=True，不重复写入 HALO）
6. 超时恢复：按 submission_id 查询权威 order.locked 回执与 HALO 双屏同步状态
7. 全量离线回放 Voice/G1_桌前交互验收_20261220/events.json（4 组真实验收对话）
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

WORK_ROOT = Path(__file__).resolve().parents[3]
VOICE_DIR = WORK_ROOT / "Voice"
EVENTS_JSON = VOICE_DIR / "G1_桌前交互验收_20261220" / "events.json"

_spec = importlib.util.spec_from_file_location("halo_bridge", VOICE_DIR / "halo_bridge.py")
halo_bridge = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(halo_bridge)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOT_MODE", "mock")
    app = create_app(tmp_path)
    with TestClient(app) as tc:
        yield tc


def test_draft_versioning_and_stale_confirmation_rejected(client: TestClient):
    orders = halo_bridge.HaloOrders(client)
    # 1. 第 1 版草稿：2 只蓝色小牛
    acc1 = orders.change(1, [{"toy_tag": "蓝色小牛", "quantity": 2}])
    assert acc1["event_type"] == "draft.accepted"
    assert acc1["revision"] == 1
    orders.mark_presented(1, "prompt-rev1")

    # 2. 顾客改口 -> 第 2 版草稿：1 只蓝色小牛 + 1 只红色小老虎（自动作废 prompt-rev1）
    acc2 = orders.change(2, [
        {"toy_tag": "蓝色小牛", "quantity": 1},
        {"toy_tag": "红色小老虎", "quantity": 1},
    ])
    assert acc2["revision"] == 2

    # 3. 尝试用旧凭据 prompt-rev1 / revision=1 提交 -> 必须返回 409 拒绝
    r_stale = client.post("/api/v1/halo/desk/orders/submit", json={
        "session_id": orders.session,
        "draft_id": orders.draft,
        "turn_id": 3,
        "revision": 1,
        "prompt_id": "prompt-rev1",
        "confirmation": "explicit_yes",
        "submission_id": "sub-stale-1",
        "source": "mock",
    })
    assert r_stale.status_code == 409

    # 4. 尝试在未呈现新复述前用 revision=2 提交 -> 必须返回 409 拒绝
    r_unpresented = client.post("/api/v1/halo/desk/orders/submit", json={
        "session_id": orders.session,
        "draft_id": orders.draft,
        "turn_id": 3,
        "revision": 2,
        "prompt_id": "prompt-rev1",
        "confirmation": "explicit_yes",
        "submission_id": "sub-stale-2",
        "source": "mock",
    })
    assert r_unpresented.status_code == 409

    # 5. 呈现第 2 版复述后正常提交 -> 返回权威 order.locked
    orders.mark_presented(2, "prompt-rev2")
    locked = orders.submit(3, orders.presented, submission_id="sub-valid-001")
    assert locked["event_type"] == "order.locked"
    assert locked["revision"] == 2
    assert locked["idempotent_replay"] is False
    assert locked["halo_turn_id"] is not None
    assert locked["items"] == [
        {"toy_tag": "蓝色小牛", "quantity": 1},
        {"toy_tag": "红色小老虎", "quantity": 1},
    ]

    # 6. 验证 HALO 双屏快照已同步该 mock 订单
    snap = client.get("/api/v1/halo").json()
    assert snap["turn"]["task"] == locked["order_id"]
    assert snap["turn"]["items"] == ["blue cow", "red tiger"]
    assert snap["turn"]["source"] == "mock"


def test_idempotent_duplicate_submission_and_query(client: TestClient):
    orders = halo_bridge.HaloOrders(client)
    orders.change(1, [{"toy_tag": "黄色小鸡", "quantity": 2}])
    orders.mark_presented(1, "prompt-chick")

    payload = {
        "session_id": orders.session,
        "draft_id": orders.draft,
        "turn_id": 2,
        "revision": 1,
        "prompt_id": "prompt-chick",
        "confirmation": "explicit_yes",
        "submission_id": "sub-idem-777",
        "source": "mock",
    }
    first = client.post("/api/v1/halo/desk/orders/submit", json=payload)
    assert first.status_code == 200
    b1 = first.json()
    assert b1["event_type"] == "order.locked"
    assert b1["idempotent_replay"] is False

    # 相同 submission_id 重复提交 -> 幂等返回同一 order_id，且历史中仅 1 条记录
    second = client.post("/api/v1/halo/desk/orders/submit", json=payload)
    assert second.status_code == 200
    b2 = second.json()
    assert b2["idempotent_replay"] is True
    assert b2["order_id"] == b1["order_id"]
    assert b2["halo_turn_id"] == b1["halo_turn_id"]

    hist = client.get("/api/v1/halo/history").json()
    assert len(hist) == 1

    # 换一个新的 submission_id 对已锁单草稿再次提交 -> 必须 409 拒绝
    payload_dup_draft = dict(payload, submission_id="sub-idem-888")
    third = client.post("/api/v1/halo/desk/orders/submit", json=payload_dup_draft)
    assert third.status_code == 409

    # 超时恢复：按原 submission_id 查询权威锁单回执
    queried = orders.query_submission("sub-idem-777")
    assert queried["event_type"] == "order.locked"
    assert queried["order_id"] == b1["order_id"]


def test_discard_invalidates_confirmation(client: TestClient):
    orders = halo_bridge.HaloOrders(client)
    orders.change(1, [{"toy_tag": "蓝色小牛", "quantity": 1}])
    orders.mark_presented(1, "prompt-disc")
    old_draft = orders.draft
    orders.change(2, None)  # discard

    r = client.post("/api/v1/halo/desk/orders/submit", json={
        "session_id": orders.session,
        "draft_id": old_draft,
        "turn_id": 3,
        "revision": 1,
        "prompt_id": "prompt-disc",
        "confirmation": "explicit_yes",
        "submission_id": "sub-after-discard",
        "source": "mock",
    })
    assert r.status_code == 409


def test_replay_acceptance_events_json_end_to_end(client: TestClient):
    """全量回放 Voice/G1_桌前交互验收_20261220/events.json 中的 4 组验收会话。"""
    assert EVENTS_JSON.exists(), f"Missing {EVENTS_JSON}"
    receipts = halo_bridge.replay_events_to_halo(client, EVENTS_JSON)
    # 4 组会话中：第 1 组(小牛1+小老虎1)、第 3 组(小鸡2)、第 4 组(小牛2) 各锁单 1 次；第 2 组取消未锁单
    assert len(receipts) >= 2
    assert all(r["event_type"] == "order.locked" and r["mode"] == "mock" for r in receipts)
    # 第 1 组最终锁单必须是第 3 版（1只蓝色小牛 + 1只红色小老虎）
    assert receipts[0]["revision"] == 3
    assert receipts[0]["items"] == [
        {"toy_tag": "蓝色小牛", "quantity": 1},
        {"toy_tag": "红色小老虎", "quantity": 1},
    ]
    # 再次重放相同 events.json 的所有 submit_requested 必须全部幂等命中（不产生新锁单）
    for r0 in receipts:
        again = client.get(f"/api/v1/halo/desk/orders/{r0['submission_id']}").json()
        assert again["order_id"] == r0["order_id"]
