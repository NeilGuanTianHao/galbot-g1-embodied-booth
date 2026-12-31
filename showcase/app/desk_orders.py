"""HALO 桌前预览订单接收端（Mock 测试契约）。

实现 P0 交接目标：
- 草稿版本机（draft_id + base_revision -> revision 递增）
- 播报呈现凭据登记（confirmation.presented -> prompt_id 绑定当前 revision 与 turn_id）
- 幂等锁单提交（submission_id 去重，严格校验 revision / prompt_id / turn_id / confirmation）
- 仅在事务提交后返回权威 order.locked 回执，并同步写入 HALO turns（ROBOT_MODE=mock，不触发物理执行）
- 支持按 submission_id 查询权威锁单与执行状态
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictInt

# 三款玩偶的权威标签映射（对齐 Voice/g1_dialogue.py 与 HALO/Showcase 目录）
TOY_CATALOG = {
    "蓝色小牛": {"halo_toy": "blue cow", "item_id": "ITEM_01"},
    "黄色小鸡": {"halo_toy": "yellow chick", "item_id": "ITEM_02"},
    "红色小老虎": {"halo_toy": "red tiger", "item_id": "ITEM_03"},
}


class StrictBody(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class ToyLine(StrictBody):
    toy_tag: Literal["蓝色小牛", "黄色小鸡", "红色小老虎"]
    quantity: StrictInt = Field(gt=0, le=5)


class DraftProposeRequest(StrictBody):
    session_id: str = Field(min_length=1, max_length=128)
    draft_id: str = Field(min_length=1, max_length=128)
    turn_id: StrictInt = Field(ge=1)
    base_revision: StrictInt = Field(ge=0)
    intent: Literal["request_toys"] = "request_toys"
    items: list[ToyLine] = Field(min_length=1, max_length=3)
    event_id: str | None = Field(default=None, max_length=128)


class DraftDiscardRequest(StrictBody):
    session_id: str = Field(min_length=1, max_length=128)
    draft_id: str = Field(min_length=1, max_length=128)
    turn_id: StrictInt = Field(ge=1)
    revision: StrictInt = Field(ge=0)
    event_id: str | None = Field(default=None, max_length=128)


class ConfirmationPresentedRequest(StrictBody):
    session_id: str = Field(min_length=1, max_length=128)
    draft_id: str = Field(min_length=1, max_length=128)
    turn_id: StrictInt = Field(ge=1)
    revision: StrictInt = Field(ge=1)
    prompt_id: str = Field(min_length=1, max_length=128)
    event_id: str | None = Field(default=None, max_length=128)


class OrderSubmitRequest(StrictBody):
    session_id: str = Field(min_length=1, max_length=128)
    draft_id: str = Field(min_length=1, max_length=128)
    turn_id: StrictInt = Field(ge=1)
    revision: StrictInt = Field(ge=1)
    prompt_id: str = Field(min_length=1, max_length=128)
    confirmation: Literal["explicit_yes"]
    submission_id: str = Field(min_length=1, max_length=128)
    source: Literal["mock"] = "mock"
    event_id: str | None = Field(default=None, max_length=128)


def _validate_unique_items(items: list[ToyLine]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    total = 0
    out: list[dict[str, Any]] = []
    for line in items:
        if line.toy_tag in seen:
            raise HTTPException(422, f"Duplicate toy_tag: {line.toy_tag}")
        seen.add(line.toy_tag)
        total += line.quantity
        meta = TOY_CATALOG[line.toy_tag]
        out.append({
            "toy_tag": line.toy_tag,
            "quantity": line.quantity,
            "halo_toy": meta["halo_toy"],
            "item_id": meta["item_id"],
        })
    if total > 5:
        raise HTTPException(422, "Total quantity exceeds mock limit (5)")
    return out


def install_desk_orders(
    api: APIRouter,
    directory: Path,
    on_order_locked: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
) -> None:
    """将桌前预览订单接收路由挂载到 /api/v1/halo/desk/*。"""
    db_path = directory / "halo.sqlite3"

    def conn() -> sqlite3.Connection:
        return sqlite3.connect(db_path)

    with conn() as c:
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS desk_drafts (
                draft_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                status TEXT NOT NULL,
                items_json TEXT NOT NULL,
                presented_json TEXT,
                submission_id TEXT,
                updated_at REAL NOT NULL
            )
            """
        )
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS desk_submissions (
                submission_id TEXT PRIMARY KEY,
                order_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                draft_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                prompt_id TEXT NOT NULL,
                receipt_json TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )

    def _get_draft(c: sqlite3.Connection, draft_id: str) -> dict[str, Any] | None:
        row = c.execute(
            "SELECT draft_id, session_id, revision, status, items_json, presented_json, submission_id, updated_at "
            "FROM desk_drafts WHERE draft_id=?",
            (draft_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "draft_id": row[0],
            "session_id": row[1],
            "revision": int(row[2]),
            "status": row[3],
            "items": json.loads(row[4]),
            "presented": json.loads(row[5]) if row[5] else None,
            "submission_id": row[6],
            "updated_at": float(row[7]),
        }

    def _get_submission(c: sqlite3.Connection, submission_id: str) -> dict[str, Any] | None:
        row = c.execute(
            "SELECT receipt_json FROM desk_submissions WHERE submission_id=?",
            (submission_id,),
        ).fetchone()
        return json.loads(row[0]) if row else None

    @api.post("/halo/desk/drafts/propose")
    async def propose_draft(body: DraftProposeRequest):
        normalized = _validate_unique_items(body.items)
        now = time.time()
        with conn() as c:
            existing = _get_draft(c, body.draft_id)
            if existing is None:
                if body.base_revision != 0:
                    raise HTTPException(409, f"Unknown draft_id with non-zero base_revision={body.base_revision}")
                new_rev = 1
                c.execute(
                    "INSERT INTO desk_drafts VALUES(?,?,?,?,?,?,?,?)",
                    (body.draft_id, body.session_id, new_rev, "open", json.dumps(normalized, ensure_ascii=False), None, None, now),
                )
            else:
                if existing["session_id"] != body.session_id:
                    raise HTTPException(409, "session_id mismatch for draft_id")
                if existing["status"] != "open":
                    raise HTTPException(409, f"Draft is {existing['status']}, cannot modify")
                if existing["revision"] != body.base_revision:
                    raise HTTPException(
                        409,
                        f"Revision conflict: expected base_revision={existing['revision']}, got {body.base_revision}",
                    )
                new_rev = existing["revision"] + 1
                # 任何改单都会立即作废旧的 confirmation.presented 凭据
                c.execute(
                    "UPDATE desk_drafts SET revision=?, items_json=?, presented_json=NULL, updated_at=? WHERE draft_id=?",
                    (new_rev, json.dumps(normalized, ensure_ascii=False), now, body.draft_id),
                )
        return {
            "event_type": "draft.accepted",
            "source": "halo.mock_order_manager",
            "session_id": body.session_id,
            "draft_id": body.draft_id,
            "turn_id": body.turn_id,
            "event_id": uuid4().hex,
            "revision": new_rev,
            "items": [{"toy_tag": x["toy_tag"], "quantity": x["quantity"]} for x in normalized],
            "mapped_items": normalized,
        }

    @api.post("/halo/desk/drafts/discard")
    async def discard_draft(body: DraftDiscardRequest):
        now = time.time()
        with conn() as c:
            existing = _get_draft(c, body.draft_id)
            if existing is None:
                # 放弃尚未提案的空草稿允许幂等成功
                if body.revision != 0:
                    raise HTTPException(404, "Draft not found")
                return {
                    "event_type": "draft.discarded",
                    "source": "halo.mock_order_manager",
                    "session_id": body.session_id,
                    "draft_id": body.draft_id,
                    "turn_id": body.turn_id,
                    "revision": 0,
                }
            if existing["session_id"] != body.session_id:
                raise HTTPException(409, "session_id mismatch")
            if existing["status"] == "locked":
                raise HTTPException(409, "Locked draft cannot be discarded")
            if existing["status"] == "discarded":
                return {
                    "event_type": "draft.discarded",
                    "source": "halo.mock_order_manager",
                    "session_id": body.session_id,
                    "draft_id": body.draft_id,
                    "turn_id": body.turn_id,
                    "revision": existing["revision"],
                }
            if existing["revision"] != body.revision:
                raise HTTPException(409, f"Revision mismatch: current={existing['revision']}, got={body.revision}")
            c.execute(
                "UPDATE desk_drafts SET status='discarded', presented_json=NULL, updated_at=? WHERE draft_id=?",
                (now, body.draft_id),
            )
        return {
            "event_type": "draft.discarded",
            "source": "halo.mock_order_manager",
            "session_id": body.session_id,
            "draft_id": body.draft_id,
            "turn_id": body.turn_id,
            "revision": body.revision,
        }

    @api.post("/halo/desk/confirmations/presented")
    async def confirmation_presented(body: ConfirmationPresentedRequest):
        now = time.time()
        with conn() as c:
            existing = _get_draft(c, body.draft_id)
            if existing is None:
                raise HTTPException(404, "Draft not found")
            if existing["session_id"] != body.session_id:
                raise HTTPException(409, "session_id mismatch")
            if existing["status"] != "open":
                raise HTTPException(409, f"Draft is {existing['status']}")
            if existing["revision"] != body.revision:
                raise HTTPException(
                    409,
                    f"Stale confirmation presentation: current revision={existing['revision']}, got={body.revision}",
                )
            presented = {
                "prompt_id": body.prompt_id,
                "revision": body.revision,
                "turn_id": body.turn_id,
                "presented_at": now,
            }
            c.execute(
                "UPDATE desk_drafts SET presented_json=?, updated_at=? WHERE draft_id=?",
                (json.dumps(presented), now, body.draft_id),
            )
        return {
            "event_type": "confirmation.recorded",
            "source": "halo.mock_order_manager",
            "session_id": body.session_id,
            "draft_id": body.draft_id,
            "revision": body.revision,
            "turn_id": body.turn_id,
            "prompt_id": body.prompt_id,
        }

    @api.post("/halo/desk/orders/submit")
    async def submit_order(body: OrderSubmitRequest):
        now = time.time()
        with conn() as c:
            # 1. 幂等性检查：相同 submission_id 重复提交只生效一次，直接返回原权威回执
            prior = _get_submission(c, body.submission_id)
            if prior is not None:
                if (
                    prior["session_id"] != body.session_id
                    or prior["draft_id"] != body.draft_id
                    or prior["revision"] != body.revision
                    or prior["prompt_id"] != body.prompt_id
                ):
                    raise HTTPException(409, "submission_id reused with different payload")
                replay = dict(prior)
                replay["idempotent_replay"] = True
                return replay

            # 2. 强校验草稿存在性、状态、版本、确认凭据与轮次衔接
            draft = _get_draft(c, body.draft_id)
            if draft is None:
                raise HTTPException(404, "Draft not found")
            if draft["session_id"] != body.session_id:
                raise HTTPException(409, "session_id mismatch")
            if draft["status"] == "discarded":
                raise HTTPException(409, "Draft has been discarded")
            if draft["status"] == "locked":
                raise HTTPException(409, f"Draft already locked under submission_id={draft['submission_id']}")
            if draft["revision"] != body.revision:
                raise HTTPException(
                    409,
                    f"Stale revision: current={draft['revision']}, submitted={body.revision}",
                )
            presented = draft.get("presented")
            if not presented:
                raise HTTPException(409, "No valid confirmation presentation proof for current revision")
            if presented["prompt_id"] != body.prompt_id or presented["revision"] != body.revision:
                raise HTTPException(409, "Confirmation prompt_id does not match latest presented revision")
            if body.turn_id != int(presented["turn_id"]) + 1:
                raise HTTPException(
                    409,
                    f"Turn mismatch: confirmation presented at turn {presented['turn_id']}, submitted at turn {body.turn_id}",
                )

            order_id = "HALO-" + uuid4().hex[:10].upper()
            receipt: dict[str, Any] = {
                "event_type": "order.locked",
                "source": "halo.mock_order_manager",
                "mode": "mock",
                "order_id": order_id,
                "submission_id": body.submission_id,
                "session_id": body.session_id,
                "draft_id": body.draft_id,
                "revision": body.revision,
                "prompt_id": body.prompt_id,
                "turn_id": body.turn_id,
                "items": [{"toy_tag": x["toy_tag"], "quantity": x["quantity"]} for x in draft["items"]],
                "mapped_items": draft["items"],
                "halo_turn_id": None,
                "halo_status": "locked",
                "idempotent_replay": False,
                "locked_at": now,
            }

            c.execute(
                "UPDATE desk_drafts SET status='locked', presented_json=NULL, submission_id=?, updated_at=? WHERE draft_id=?",
                (body.submission_id, now, body.draft_id),
            )
            c.execute(
                "INSERT INTO desk_submissions VALUES(?,?,?,?,?,?,?,?)",
                (
                    body.submission_id,
                    order_id,
                    body.session_id,
                    body.draft_id,
                    body.revision,
                    body.prompt_id,
                    json.dumps(receipt, ensure_ascii=False),
                    now,
                ),
            )

        # 3. 同步写入 HALO 双屏展示（mock 模式，不触发真实机器人动作）
        if on_order_locked is not None:
            halo_turn = await on_order_locked(receipt)
            receipt["halo_turn_id"] = halo_turn.get("id")
            receipt["halo_status"] = halo_turn.get("status")
            with conn() as c:
                c.execute(
                    "UPDATE desk_submissions SET receipt_json=? WHERE submission_id=?",
                    (json.dumps(receipt, ensure_ascii=False), body.submission_id),
                )

        return receipt

    @api.get("/halo/desk/orders/{submission_id}")
    async def query_order(submission_id: str):
        with conn() as c:
            rec = _get_submission(c, submission_id)
        if rec is None:
            raise HTTPException(404, "Submission not found")
        return rec

    @api.get("/halo/desk/drafts/{draft_id}")
    async def query_draft(draft_id: str):
        with conn() as c:
            draft = _get_draft(c, draft_id)
        if draft is None:
            raise HTTPException(404, "Draft not found")
        return draft
