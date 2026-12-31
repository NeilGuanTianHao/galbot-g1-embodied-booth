"""Single writer. Commit before notifying subscribers, never await inside a transition."""
import asyncio
from contextlib import contextmanager
import json
import sqlite3
from pathlib import Path
from uuid import uuid4

from .conversation import ASR, ConversationManager, TTS, VoiceStatus, new_session, now
from .mock_conversation import playback
from .trace import ConversationAdapter, DecisionAdapter, RobotFeedbackAdapter, apply_event, new_trace, unit_window
from .adapters import AudioAdapter, VideoAdapter
from .language_io import LanguageUpdate, unconfigured
from .mission import MissionManager, idle

ROOT = Path(__file__).resolve().parents[1]


def defaults(name):
    return json.loads((ROOT / "config" / (name + ".json")).read_text())


class DemoEngine:
    def __init__(self, directory, robot, *, external_speech=False):
        self.external_speech = external_speech
        self.robot = robot
        self.audio = AudioAdapter(defaults("audio"))
        self.db = sqlite3.connect(directory / "missions.sqlite3")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS state(id INTEGER PRIMARY KEY, data TEXT);
            CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, data TEXT);
            CREATE TABLE IF NOT EXISTS orders(id TEXT PRIMARY KEY, data TEXT);
        """)
        row = self.db.execute("SELECT data FROM state WHERE id=1").fetchone()
        self.data = json.loads(row[0]) if row else dict(
            items=defaults("items"), cameras=defaults("cameras"), camera="stereo",
            offline="", mission=idle(), sequence=0)
        # 若历史 SQLite 中仍是旧占位商品或未配置相机，自动刷新为最新 config/*.json
        if any(i.get("name_en") == "Toy 01" for i in self.data.get("items", [])):
            self.data["items"] = defaults("items")
        if any(c.get("status") == "NOT_CONFIGURED" for c in self.data.get("cameras", [])):
            self.data["cameras"] = defaults("cameras")
        self.data.setdefault("language_io", unconfigured())
        self.conversation = ConversationManager(self.data.setdefault("conversation", new_session()))
        self.playback_worker = None
        self.manager = MissionManager(self.data["mission"])
        self.clients = {}
        self.decisions = DecisionAdapter()
        self.feedback = RobotFeedbackAdapter()
        self.batch = None
        self.worker = None
        self.retry = None
        if self.m["status"] == "RUNNING":
            self.transition(self.manager.interrupt("restart"))
        if self.data["offline"]:
            self.recheck()
        if self.conversation.state["status"] not in ("IDLE", "ERROR"):
            self.observe(VoiceStatus(status="ERROR"), mock=self.conversation.state["mock"])
        self.emit("SERVICE_READY", "Simulator ready", "模拟器就绪")

    @property
    def m(self):
        return self.manager.state

    @property
    def catalog(self):
        return {item["item_id"]: item for item in self.data["items"]}

    @property
    def active(self):
        return self.m["status"] == "RUNNING" or bool(self.m["fault"])

    def snapshot(self):
        data, m = self.data, self.m
        return dict(**m, **data["language_io"], sequence=data["sequence"], items=data["items"],
                    conversation=self.conversation.snapshot(), trace=data.get("trace"),
                    units=unit_window(m, data.get("trace"), self.catalog),
                    cameras=[VideoAdapter.public(c, data["offline"]) for c in data["cameras"]],
                    camera=data["camera"], mode=self.robot.status()["mode"],
                    robot="OFFLINE" if m["fault"] == "robot" else "MOCK SIMULATOR READY",
                    audio=self.audio.status(m["fault"]), display_count=list(self.clients.values()).count("display"))

    def update_language(self, update: LanguageUpdate):
        changes = update.changes()
        self.data["language_io"].update(changes)
        self.emit("LANGUAGE_IO_UPDATED", "Language interaction updated", "语言交互已更新",
                  source="mock", delta=changes)

    def observe(self, observation, *, mock=True):
        with self.transaction():
            self._observe(observation, mock)

    def _observe(self, observation, mock):
        changes = self.conversation.apply(observation, mock=mock)
        if not changes:
            return
        for key in ("input_language", "output_language"):
            if key in changes:
                self.data["language_io"][key] = changes[key]
        session = self.conversation.state["session_id"]
        task = changes.get("message", {}).get("task_id") or observation.task_id or ""
        turn = observation.turn_id or ""
        source = "mock" if mock else changes.get("message", {}).get("source", "audio")
        if "message" in changes:
            self.emit("CONVERSATION_MESSAGE_UPDATED", "Conversation message updated", "对话消息已更新",
                      source=source, task=task, turn=turn, delta={"session_id": session, **changes})
        if "status" in changes:
            self.emit("CONVERSATION_STATUS_UPDATED", "Voice status updated", "语音状态已更新",
                      source=source, task=task, turn=turn, delta={"session_id": session, "status": changes["status"]})

    def stop_playback(self):
        if self.playback_worker:
            self.playback_worker.cancel()
            self.playback_worker = None

    def play(self, options):
        self.stop_playback()
        async def run_conversation():
            for observation in playback(options.scenario):
                if observation:
                    self.observe(observation)
                await asyncio.sleep(options.interval)
        self.playback_worker = asyncio.create_task(run_conversation())

    def emit(self, event, en=None, zh=None, source=None, status=None, *, delta=None, speech=None, task=None, turn=None, project=False):
        data, m = self.data, self.m
        order = m["order"] or {}
        trace = data.get("trace") or {}
        if task is None:
            task = order.get("task_id", "")
        if turn is None:
            turn = trace.get("turn_id", "")
        data["sequence"] += 1
        seq = data["sequence"]
        item = self.catalog.get(m["current"], {})
        record = dict(schema_version="1.0", event_id="evt_"+uuid4().hex, sequence=seq,
                      timestamp=now().astimezone().isoformat(timespec="milliseconds"),
                      source=source or ("system" if en else "mock"), event_type=event,
                      task_id=task, turn_id=turn, mode="LIVE" if source in ("asr", "tts", "audio") else "MOCK",
                      order_id=order.get("order_id", "") if task == order.get("task_id") else "",
                      stage=m["stage"], status=status or m["status"],
                      payload=dict(item_id=m["current"], tray_id=item.get("tray_id", ""),
                                   item_index=m["index"], total_items=order.get("total_quantity", 0),
                                   completed=m["completed"], remaining=m["remaining"], camera=data["camera"]),
                      message=dict(en=en, zh=zh) if en else m["message"])
        if delta is not None:
            record["payload"] = delta
        if event == "ASR_RESULT":
            record["payload"]["text"] = m["request"]
            if speech:
                record["payload"].update(speech.model_dump(mode="json", exclude_none=True))
        if event == "ORDER_PARSED":
            record["payload"]["items"] = order["items"]
        if isinstance(speech, TTS):
            record["payload"].update(speech.model_dump(mode="json", exclude_none=True))
        if project:
            apply_event(trace, record)
        row = (seq, json.dumps(record), event, delta is None)
        if self.batch is not None:
            self.batch.append(row)
        else:
            self.commit([row])

    @contextmanager
    def transaction(self):
        """Commit a complete transition before notifying either screen."""
        if self.batch is not None:
            yield
            return
        self.batch = []
        try:
            yield
            if self.batch:
                self.commit(self.batch)
        finally:
            self.batch = None

    def commit(self, rows):
        data, m = self.data, self.m
        order = m["order"]
        with self.db:
            if order and any(write_order for _, _, _, write_order in rows):
                order["status"] = m["status"]
                self.db.execute("INSERT INTO orders VALUES(?,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data",
                                (order["order_id"], json.dumps(order)))
            self.db.executemany("INSERT INTO events VALUES(?,?)", [(r[0], r[1]) for r in rows])
            self.db.execute("REPLACE INTO state VALUES(1,?)", (json.dumps(data),))
        for _, raw, event, _ in rows:
            self.notify(raw, event)

    def notify(self, raw, event):
        for queue in self.clients:
            if queue.full():
                queue.get_nowait()  # A slow consumer will reload the latest snapshot.
            queue.put_nowait(raw if event != "SOCKET_LOST" else None)

    def start(self, demo, scenario=None):
        order = demo.order(self.catalog)
        self.stop_playback()
        self.manager.begin(demo, order)
        self.data["trace"] = new_trace(order, scenario)
        self.tick()
        self.worker = asyncio.create_task(self.run(prelude=scenario == "H"))

    def tick(self):
        if self.m["failure"] == "camera" and self.m["stage"] == "PICKING_FROM_TRAY":
            self.m["failure"] = "none"
            self.data["offline"] = self.data["camera"]
            self.emit("CAMERA_OFFLINE", "Camera offline", "模拟断流", "mock", "OFFLINE")
            self.retry = asyncio.get_running_loop().call_later(5, self.recheck)
        self.transition(self.manager.advance(self.catalog))

    def transition(self, event):
        trace = self.data.get("trace")
        order = self.m["order"]
        if not trace and order:
            # Legacy tasks have no historical trace. Record only new acknowledgements.
            trace = self.data["trace"] = new_trace(order, None)
        observation = None if self.external_speech else ConversationAdapter.observation(event, self.m, trace)
        with self.transaction():
            self.emit(event, speech=observation)
            if observation:
                fields = dict(task_id=trace["task_id"], turn_id=trace["turn_id"])
                try:
                    self.observe(observation.model_copy(update=fields))
                except ValueError:
                    self.observe(VoiceStatus(status="ERROR", **fields))
            adapters = (self.decisions.events(event, self.m, trace, self.catalog, observation),
                        self.feedback.events(event, self.m, trace, self.catalog))
            for adapter in adapters:
                for name, source, payload in adapter:
                    if self.external_speech and payload.get("phase") == "PERCEPTION":
                        continue
                    self.emit(name, source=source, delta=payload, project=True)

    def recheck(self):
        self.data["offline"] = ""
        self.emit("CAMERA_RECHECK", "Camera not configured", "重试后仍未配置", "mock", "NOT_CONFIGURED")

    async def run(self, prelude=False):
        if prelude:
            trace = self.data["trace"]
            for speech in ConversationAdapter.prelude(trace):
                await asyncio.sleep(self.m["interval"])
                self.observe(speech.model_copy(update={"task_id": trace["task_id"]}))
        while self.m["status"] == "RUNNING":
            await asyncio.sleep(self.m["interval"])
            self.tick()

    def resume(self):
        self.stop_playback()
        if not self.external_speech:
            self.observe(VoiceStatus(status="IDLE"))
        self.emit(self.manager.resume())
        self.worker = asyncio.create_task(self.run())

    def stop(self, reset=False):
        if self.worker:
            self.worker.cancel()
        if self.active:
            self.transition(self.manager.interrupt("cancel", "操作员已重置" if reset else "操作员已停止演示"))
            if not reset and not self.external_speech:
                self.observe(VoiceStatus(status="IDLE"))
        if reset:
            self.stop_playback()
            self.conversation.reset()
            if self.retry:
                self.retry.cancel()
            self.data["offline"] = ""
            self.data["language_io"] = unconfigured()
            self.m.update(idle())
            self.data.pop("trace", None)
            self.emit("DEMO_RESET", "Demo reset", "演示已重置", "mock")

    def sync_live(self, body: dict):
        """接收真实机器人执行链路与语音控制台的实时状态推送，同步驱动 /display 与 /operator 全部面板。"""
        kind = str(body.get("kind") or "").strip().lower()
        doll_to_id = {"cow": "ITEM_01", "tiger": "ITEM_02", "chick": "ITEM_03"}
        doll_names = {
            "cow": ("Blue Cow", "蓝色小牛"),
            "tiger": ("Red Tiger", "红色小老虎"),
            "chick": ("Yellow Chick", "黄色小鸡"),
        }

        if kind == "chat":
            role = str(body.get("role") or "status").lower()
            text = str(body.get("text") or "").strip()
            turn_id = str(body.get("turn_id") or f"LIVE-{uuid4().hex[:6]}")
            status = str(body.get("status") or "IDLE").upper()
            if role == "user" and text:
                self.observe(ASR(transcript=text, detected_language="zh-CN", status="FINAL", turn_id=turn_id, message_id=f"{turn_id}-u"), mock=False)
                self.observe(VoiceStatus(status="THINKING", turn_id=turn_id), mock=False)
            elif role == "assistant" and text:
                st = status if status in ("READY", "SPEAKING", "COMPLETED", "FAILED") else "COMPLETED"
                try:
                    self.observe(TTS(response_text=text, output_language="zh-CN", tts_status=st, turn_id=turn_id, message_id=f"{turn_id}-a"), mock=False)
                except ValueError:
                    self.observe(ASR(transcript="[机器人主动播报]", detected_language="zh-CN", status="FINAL", turn_id=turn_id, message_id=f"{turn_id}-u"), mock=False)
                    self.observe(TTS(response_text=text, output_language="zh-CN", tts_status=st, turn_id=turn_id, message_id=f"{turn_id}-a"), mock=False)
                self.observe(VoiceStatus(status="SPEAKING" if st == "SPEAKING" else "IDLE", turn_id=turn_id), mock=False)
            else:
                v_st = status if status in ("IDLE", "LISTENING", "TRANSCRIBING", "THINKING", "GENERATING_RESPONSE", "SPEAKING", "ERROR") else "IDLE"
                self.observe(VoiceStatus(status=v_st, turn_id=turn_id), mock=False)
            return self.snapshot()

        if kind == "start":
            if self.worker:
                self.worker.cancel()
            dolls = [str(d).lower() for d in (body.get("dolls") or ["cow"]) if str(d).lower() in doll_to_id]
            if not dolls:
                dolls = ["cow"]
            delivery_mode = str(body.get("delivery_mode") or ("basket" if len(dolls) > 1 else "hand")).lower()
            is_basket = (delivery_mode == "basket") or (len(dolls) > 1)
            counts = {}
            order_keys = []
            for d in dolls:
                iid = doll_to_id[d]
                if iid not in counts:
                    counts[iid] = 0
                    order_keys.append(iid)
                counts[iid] += 1
            items_lines = [{"item_id": iid, "quantity": counts[iid]} for iid in order_keys]
            total = len(dolls)
            task_id = f"LIVE-{uuid4().hex[:8].upper()}"
            order = dict(
                order_id=f"ORD-{task_id[-6:]}",
                task_id=task_id,
                items=items_lines,
                total_quantity=total,
                fulfillment_mode="BASKET_HANDOVER" if is_basket else "SINGLE_HANDOVER",
                created_at=now().isoformat(),
            )
            req_text = str(body.get("request_text") or "").strip()
            if not req_text:
                req_text = "、".join(doll_names[d][1] for d in dolls) + ("（自适应放置进篮子）" if is_basket else "（左臂骨架交付）")
            self.m.update(idle())
            self.m.update(
                order=order,
                status="RUNNING",
                stage="TASK_PLANNING",
                phase="PLAN",
                parsed=True,
                request=req_text,
                completed=0,
                remaining=total,
                current=doll_to_id[dolls[0]],
                index=1,
                delivered=False,
                fault="",
                milestones=["ORDER"],
                visited=["PERCEIVE", "UNDERSTAND", "DECISION", "PLAN"],
                message=dict(
                    en="Starting live robot pipeline",
                    zh=f"正在启动实机链路：{req_text}",
                ),
            )
            cycle = (
                ["PICKING_FROM_TRAY", "MOVING_TO_RIGHT_TABLE", "PLACING_ITEM_IN_BASKET", "RETURNING_TO_PICKUP_POSITION"]
                if is_basket
                else ["PICKING_FROM_TRAY", "MOVING_TO_RIGHT_TABLE", "HANDING_OVER_ITEM"]
            )
            intent_items = []
            for line in items_lines:
                prod = self.catalog.get(line["item_id"], {})
                intent_items.append(dict(
                    item_id=line["item_id"],
                    quantity=line["quantity"],
                    name_en=prod.get("name_en", line["item_id"]),
                    name_zh=prod.get("name_zh", line["item_id"]),
                    tray_id=prod.get("tray_id", ""),
                ))
            self.data["trace"] = dict(
                task_id=task_id,
                turn_id=f"LIVE-{task_id[-4:]}",
                scenario=None,
                mode="LIVE",
                sequence=0,
                phase="EXECUTION",
                stages=dict(
                    PERCEPTION="DONE",
                    UNDERSTANDING="DONE",
                    DECISION="DONE",
                    PLANNING="DONE",
                    EXECUTION="RUNNING",
                    VERIFICATION="PENDING",
                ),
                perception=dict(audio=True, language="zh-CN", asr="FINAL"),
                intent=dict(intent="ORDER_ITEMS", items=intent_items, total=total, fixture_names=False),
                decision=dict(
                    strategy="BASKET_HANDOVER" if is_basket else "SINGLE_HANDOVER",
                    reason="MULTIPLE_ITEMS" if is_basket else "ONE_ITEM",
                ),
                plan=dict(
                    cycle=cycle,
                    repeat=total,
                    final="HANDING_OVER_LARGE_BASKET" if is_basket else None,
                    items=items_lines,
                ),
                robot=dict(
                    step=1,
                    action="RETURNING_TO_PICKUP_POSITION",
                    status="RUNNING",
                    item_id=doll_to_id[dolls[0]],
                    tray_id=self.catalog.get(doll_to_id[dolls[0]], {}).get("tray_id", ""),
                    completed=0,
                    remaining=total,
                ),
                checks={},
                result=None,
                plan_status="RUNNING",
            )
            self.emit("TASK_PLANNED", "Live task started", f"实机任务已启动：{req_text}", source="live_robot", task=task_id)
            return self.snapshot()

        if kind == "stage":
            m = self.m
            trace = self.data.get("trace")
            if not trace or not m.get("order"):
                return self.snapshot()
            st = str(body.get("stage") or "").upper()
            doll = str(body.get("doll") or "").lower()
            item_id = doll_to_id.get(doll, m.get("current") or "ITEM_01")
            tray_id = self.catalog.get(item_id, {}).get("tray_id", "")
            idx = int(body.get("item_index") or m.get("index") or 1)
            total = int(m["order"]["total_quantity"])
            completed = int(body["completed"]) if "completed" in body and body["completed"] is not None else int(m.get("completed", 0))
            remaining = max(0, total - completed)
            en_msg = str(body.get("en") or "")
            zh_msg = str(body.get("zh") or "")

            stage_map = {
                "RESTORE": ("TASK_PLANNING", "RETURNING_TO_PICKUP_POSITION", 1, "Restoring ready pose", "恢复基准姿态并张开左夹爪"),
                "MOVE_B_TO_A": ("RETURNING_TO_PICKUP_POSITION", "RETURNING_TO_PICKUP_POSITION", 2, "Moving B -> A (ArUco 34)", "退步防碰 · 横移前往抓取柜前 (ArUco 34)"),
                "GRASP": ("PICKING_FROM_TRAY", "PICKING_FROM_TRAY", 3, "SAM 3 calibrated picking", "SAM 3 视觉标定相对位姿抓取中"),
                "GRASP_RETRY": ("PICKING_FROM_TRAY", "PICKING_FROM_TRAY", 3, "First grasp failed · Retrying second grasp", "第一次抓取失败，尝试第二次抓取。"),
                "GRASPED": ("MOVING_TO_RIGHT_TABLE", "MOVING_TO_RIGHT_TABLE", 4, "Doll grasped · moving A -> B", "三路 OR 校验抓稳 · 准备返回桌前"),
                "MOVE_A_TO_B": ("MOVING_TO_RIGHT_TABLE", "MOVING_TO_RIGHT_TABLE", 4, "Moving A -> B (ArUco 45)", "ArUco 45 视觉闭环横移至交付桌前"),
                "PLACE_BASKET": ("PLACING_ITEM_IN_BASKET", "PLACING_ITEM_IN_BASKET", 5, "SAM 3 adaptive basket drop", "SAM 3 自适应高空防碰撞放入篮子"),
                "HANDOVER": ("HANDING_OVER_ITEM", "HANDING_OVER_ITEM", 5, "Pose-track handover", "左臂骨架视觉追踪手递 · 力矩/闭爪松爪"),
                "PLACED": ("PLACING_ITEM_IN_BASKET", "PLACING_ITEM_IN_BASKET", 6, "Placed in basket", "玩偶已安全放入篮子"),
                "COMPLETE": ("COMPLETED", "HANDING_OVER_LARGE_BASKET" if m["order"]["fulfillment_mode"] == "BASKET_HANDOVER" else "HANDING_OVER_ITEM", 7, "Mission complete", "全部交付完成 · 恢复迎宾姿态"),
                "FAILED": ("FAILED", trace["robot"]["action"] if trace.get("robot") else "PICKING_FROM_TRAY", 0, "Task interrupted", "实机流程异常中断"),
            }
            m_stage, r_action, step_no, def_en, def_zh = stage_map.get(st, ("PICKING_FROM_TRAY", "PICKING_FROM_TRAY", 3, st, st))
            if st == "GRASP_RETRY" and not zh_msg:
                _cn_ord = {1: "一", 2: "二", 3: "三", 4: "四", 5: "五"}
                nxt = int(body.get("attempt") or 2)
                prv = max(1, nxt - 1)
                def_zh = f"第{_cn_ord.get(prv, str(prv))}次抓取失败，尝试第{_cn_ord.get(nxt, str(nxt))}次抓取。"
                def_en = f"Grasp #{prv} failed · Retrying grasp #{nxt}"
            en_txt = en_msg or def_en
            zh_txt = zh_msg or def_zh

            m["stage"] = m_stage
            m["current"] = item_id
            m["index"] = idx
            m["completed"] = completed
            m["remaining"] = remaining
            m["message"] = dict(en=en_txt, zh=zh_txt)

            ms = m.setdefault("milestones", [])
            if st in ("GRASP", "GRASPED") and "PICK" not in ms:
                ms.append("PICK")
            if st in ("MOVE_A_TO_B", "GRASPED") and "MOVE" not in ms:
                ms.append("MOVE")
            if st in ("HANDOVER", "PLACE_BASKET", "PLACED") and "HANDOVER" not in ms:
                ms.append("HANDOVER")

            trace["robot"] = dict(
                step=step_no,
                action=r_action,
                status="FAILED" if st == "FAILED" else ("RESULT_VERIFIED" if st == "COMPLETE" else "RUNNING"),
                item_id=item_id,
                tray_id=tray_id,
                completed=completed,
                remaining=remaining,
            )
            if st == "GRASPED":
                trace["checks"]["PICK"] = dict(result="MOCK_PASS", stage="GRASPED")
            elif st == "PLACED":
                trace["checks"]["PLACE"] = dict(result="MOCK_PASS", stage="PLACED")
            elif st == "COMPLETE":
                m["status"] = "COMPLETED"
                m["delivered"] = True
                m["completed"] = total
                m["remaining"] = 0
                if "COMPLETE" not in ms:
                    ms.append("COMPLETE")
                trace["checks"]["HANDOVER"] = dict(result="MOCK_PASS", stage="COMPLETE")
                if m["order"]["fulfillment_mode"] == "BASKET_HANDOVER":
                    trace["checks"]["PLACE"] = dict(result="MOCK_PASS", stage="COMPLETE")
                trace["stages"]["EXECUTION"] = "DONE"
                trace["stages"]["VERIFICATION"] = "DONE"
                trace["phase"] = "VERIFICATION"
                trace["result"] = "MOCK_PASS"
            elif st == "FAILED":
                m["status"] = "FAILED"
                m["fault"] = "pick"
                trace["stages"]["EXECUTION"] = "FAILED"
                trace["stages"]["VERIFICATION"] = "FAILED"
                trace["result"] = "FAILED"
            else:
                m["status"] = "RUNNING"
                trace["phase"] = "EXECUTION"
                trace["stages"]["EXECUTION"] = "RUNNING"

            self.emit("ROBOT_ACTION_FEEDBACK", en_txt, zh_txt, source="live_robot", status=m["status"], task=trace["task_id"])
            return self.snapshot()

        return self.snapshot()

    def close(self):
        self.stop_playback()
        if self.worker:
            self.worker.cancel()
        if self.retry:
            self.retry.cancel()
        self.db.close()
