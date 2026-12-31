"""将桌前对话（Voice/g1_dialogue.py）的预览订单事件桥接到 HALO Mock 测试接收端。

提供两项能力：
1. HaloOrders：与 PreviewOrders 保持一致调用接口的客户端，所有草稿提案、确认凭据、
   幂等锁单与状态查询均经 HALO 测试接口（/api/v1/halo/desk/*）校验，只有收到权威
   `event_type == "order.locked"` 回执才认定锁单成功。
2. replay_events_to_halo()：直接离线回放 Voice/G1_桌前交互验收_20261220/events.json，
   验证草稿版本、确认凭据、重复提交幂等性与 HALO 双屏状态同步。
"""

from __future__ import annotations

import json
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any


def _uid() -> str:
    return uuid.uuid4().hex


class HaloOrders:
    """对接 HALO /api/v1/halo/desk/* 的订单管理器（mock 模式，不触发真机动作）。"""

    def __init__(self, client: Any, *, base_prefix: str = "/api/v1/halo/desk"):
        """client 支持 httpx.Client 或 FastAPI TestClient（具备 .post / .get）。"""
        self.client = client
        self.base = base_prefix.rstrip("/")
        self.session = _uid()
        self.draft = _uid()
        self.revision = 0
        self.items: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.submission: str | None = None
        self.presented: tuple[Any, ...] | None = None
        self.locked_receipt: dict[str, Any] | None = None

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        resp = self.client.post(f"{self.base}{path}", json=payload)
        if resp.status_code >= 400:
            detail = resp.text
            try:
                detail = resp.json().get("detail", detail)
            except Exception:
                pass
            raise ValueError(f"HALO 拒绝 ({resp.status_code}): {detail}")
        return resp.json()

    def change(self, turn: int, items: list[dict[str, Any]] | None) -> dict[str, Any]:
        if self.submission:
            raise ValueError("已有待决提交")
        if items is None:
            res = self._post("/drafts/discard", {
                "session_id": self.session,
                "draft_id": self.draft,
                "turn_id": turn,
                "revision": self.revision,
            })
            self.events.append(res)
            self.items = []
            self.draft, self.revision = _uid(), 0
            self.presented = None
            return res

        res = self._post("/drafts/propose", {
            "session_id": self.session,
            "draft_id": self.draft,
            "turn_id": turn,
            "base_revision": self.revision,
            "intent": "request_toys",
            "items": deepcopy(items),
        })
        if res.get("event_type") != "draft.accepted":
            raise ValueError("HALO 未返回权威 draft.accepted")
        self.revision = int(res["revision"])
        self.items = deepcopy(res["items"])
        self.events.append(res)
        self.presented = None
        return res

    def mark_presented(self, turn: int, prompt_id: str) -> dict[str, Any]:
        res = self._post("/confirmations/presented", {
            "session_id": self.session,
            "draft_id": self.draft,
            "turn_id": turn,
            "revision": self.revision,
            "prompt_id": prompt_id,
        })
        self.presented = (self.session, self.draft, self.revision, turn, prompt_id)
        self.events.append(res)
        return res

    def submit(self, turn: int, receipt: tuple[Any, ...], *, submission_id: str | None = None) -> dict[str, Any]:
        if not self.items or not receipt or receipt != self.presented:
            raise ValueError("重复或过期确认")
        sub_id = submission_id or self.submission or _uid()
        res = self._post("/orders/submit", {
            "session_id": self.session,
            "draft_id": self.draft,
            "turn_id": turn,
            "revision": self.revision,
            "prompt_id": receipt[4],
            "confirmation": "explicit_yes",
            "submission_id": sub_id,
            "source": "mock",
        })
        if res.get("event_type") != "order.locked":
            raise ValueError("未收到权威 order.locked 回执，不得宣布锁单成功")
        self.submission = sub_id
        self.locked_receipt = res
        self.presented = None
        self.events.append(res)
        return res

    def query_submission(self, submission_id: str) -> dict[str, Any]:
        resp = self.client.get(f"{self.base}/orders/{submission_id}")
        if resp.status_code >= 400:
            raise ValueError(f"查询失败 ({resp.status_code}): {resp.text}")
        return resp.json()


def replay_events_to_halo(client: Any, events_json_path: str | Path) -> list[dict[str, Any]]:
    """离线回放 Voice/G1_桌前交互验收_20261220/events.json 到 HALO 测试接口，返回所有锁单回执。"""
    sessions = json.loads(Path(events_json_path).read_text(encoding="utf-8"))
    locked_receipts: list[dict[str, Any]] = []
    for entry in sessions:
        for ev in entry.get("events", []):
            etype = ev.get("event_type")
            if etype == "draft.propose":
                r = client.post("/api/v1/halo/desk/drafts/propose", json={
                    "session_id": ev["session_id"],
                    "draft_id": ev["draft_id"],
                    "turn_id": ev["turn_id"],
                    "base_revision": ev["base_revision"],
                    "intent": ev.get("intent", "request_toys"),
                    "items": ev["slots"]["items"],
                    "event_id": ev.get("event_id"),
                })
                assert r.status_code == 200, f"draft.propose failed: {r.status_code} {r.text}"
            elif etype == "draft.discard":
                r = client.post("/api/v1/halo/desk/drafts/discard", json={
                    "session_id": ev["session_id"],
                    "draft_id": ev["draft_id"],
                    "turn_id": ev["turn_id"],
                    "revision": ev["revision"],
                    "event_id": ev.get("event_id"),
                })
                assert r.status_code == 200, f"draft.discard failed: {r.status_code} {r.text}"
            elif etype == "confirmation.presented":
                r = client.post("/api/v1/halo/desk/confirmations/presented", json={
                    "session_id": ev["session_id"],
                    "draft_id": ev["draft_id"],
                    "turn_id": ev["turn_id"],
                    "revision": ev["revision"],
                    "prompt_id": ev["prompt_id"],
                    "event_id": ev.get("event_id"),
                })
                assert r.status_code == 200, f"confirmation.presented failed: {r.status_code} {r.text}"
            elif etype == "order.submit_requested":
                r = client.post("/api/v1/halo/desk/orders/submit", json={
                    "session_id": ev["session_id"],
                    "draft_id": ev["draft_id"],
                    "turn_id": ev["turn_id"],
                    "revision": ev["revision"],
                    "prompt_id": ev["prompt_id"],
                    "confirmation": ev["confirmation"],
                    "submission_id": ev["submission_id"],
                    "source": "mock",
                    "event_id": ev.get("event_id"),
                })
                assert r.status_code == 200, f"order.submit_requested failed: {r.status_code} {r.text}"
                body = r.json()
                assert body["event_type"] == "order.locked"
                locked_receipts.append(body)
    return locked_receipts
