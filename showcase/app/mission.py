"""The cursor identifies the next mock acknowledgement, never elapsed progress."""
from typing import NamedTuple
from enum import Enum


class Stage(str, Enum):
    IDLE = "IDLE"
    WAITING_FOR_CUSTOMER = "WAITING_FOR_CUSTOMER"
    AUDIO_LISTENING = "AUDIO_LISTENING"
    ASR_PROCESSING = "ASR_PROCESSING"
    ORDER_UNDERSTANDING = "ORDER_UNDERSTANDING"
    ORDER_PARSED = "ORDER_PARSED"
    TASK_PLANNING = "TASK_PLANNING"
    PATH_PLANNING = "PATH_PLANNING"
    PICKING_FROM_TRAY = "PICKING_FROM_TRAY"
    MOVING_TO_RIGHT_TABLE = "MOVING_TO_RIGHT_TABLE"
    HANDING_OVER_ITEM = "HANDING_OVER_ITEM"
    PLACING_ITEM_IN_BASKET = "PLACING_ITEM_IN_BASKET"
    RETURNING_TO_PICKUP_POSITION = "RETURNING_TO_PICKUP_POSITION"
    CHECK_REMAINING_ITEMS = "CHECK_REMAINING_ITEMS"
    HANDING_OVER_LARGE_BASKET = "HANDING_OVER_LARGE_BASKET"
    COMPLETED = "COMPLETED"
    PAUSED = "PAUSED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"
    SAFETY_STOP = "SAFETY_STOP"
    RECOVERING = "RECOVERING"
    CONNECTION_LOST = "CONNECTION_LOST"


class Step(NamedTuple):
    event: str
    stage: Stage
    phase: str
    en: str
    zh: str


S = Stage
INTRO = (
    Step("CUSTOMER_WAIT", S.WAITING_FOR_CUSTOMER, "", "Waiting for customer", "等待顾客"),
    Step("AUDIO_INPUT_STARTED", S.AUDIO_LISTENING, "PERCEIVE", "Listening", "正在聆听顾客需求"),
    Step("AUDIO_INPUT_RECEIVED", S.AUDIO_LISTENING, "PERCEIVE", "Request received", "已接收语音"),
    Step("ASR_PROCESSING", S.ASR_PROCESSING, "UNDERSTAND", "Recognizing speech", "正在识别语音"),
    Step("ASR_RESULT", S.ORDER_UNDERSTANDING, "UNDERSTAND", "Understanding", "正在理解顾客需求"),
    Step("ORDER_PARSING", S.ORDER_UNDERSTANDING, "UNDERSTAND", "Understanding", "正在解析商品与数量"),
    Step("ORDER_PARSED", S.ORDER_PARSED, "UNDERSTAND", "Order confirmed", "订单解析完成"),
    Step("TTS_STARTED", S.ORDER_PARSED, "UNDERSTAND", "Responding", "正在确认订单"),
    Step("TTS_COMPLETED", S.ORDER_PARSED, "UNDERSTAND", "Response ready", "语音合成完成"),
    Step("AUDIO_OUTPUT_COMPLETED", S.ORDER_PARSED, "UNDERSTAND", "Order confirmed", "订单确认完毕"),
    Step("TASK_PLANNED", S.TASK_PLANNING, "PLAN", "Planning task", "规划抓取与交付顺序"),
)
COMMON = (
    Step("ITEM_PICK_STARTED", S.PICKING_FROM_TRAY, "ACT", "Picking from tray", "正在从托盘抓取"),
    Step("ITEM_PICKED", S.MOVING_TO_RIGHT_TABLE, "ACT", "Moving to right table", "已抓取 · 正在平移至右侧桌子"),
)
BASKET = COMMON + (
    Step("PLACE_STARTED", S.PLACING_ITEM_IN_BASKET, "ACT", "Placing in basket", "正在放入大号篮子"),
    Step("ITEM_PLACED", S.RETURNING_TO_PICKUP_POSITION, "ACT", "Returning to pickup", "已放入大号篮子 · 返回抓取位置"),
    Step("RETURN_COMPLETED", S.CHECK_REMAINING_ITEMS, "ACT", "Checking order", "已返回 · 核对剩余商品"),
)
SINGLE = COMMON + (Step("HANDOVER_STARTED", S.HANDING_OVER_ITEM, "ACT", "Handing over item", "正在将玩偶递给桌对面的顾客"),)
FINAL = Step("BASKET_HANDOVER_STARTED", S.HANDING_OVER_LARGE_BASKET, "ACT", "Handing over basket", "正在将大号篮子递给桌对面的顾客")

# The event being intercepted has not succeeded yet.
FAULTS = {
    "verify": ("ITEM_DELIVERED", "VERIFICATION_FAILED", S.FAILED, "Verification failed", "递交动作已完成 · 验证失败"),
    "pick": ("ITEM_PICKED", "PICK_FAILED", S.FAILED, "Task interrupted", "抓取失败"),
    "place": ("ITEM_PLACED", "PLACE_FAILED", S.FAILED, "Task interrupted", "放置失败"),
    "audio": ("AUDIO_INPUT_RECEIVED", "AUDIO_SERVICE_ERROR", S.CONNECTION_LOST, "Audio service offline", "语音服务已断开"),
    "parse": ("ORDER_PARSED", "PARSE_ERROR", S.FAILED, "Unable to understand order", "无法理解订单"),
    "websocket": ("ITEM_PICKED", "SOCKET_LOST", S.CONNECTION_LOST, "Reconnecting", "模拟通信中断 · 等待恢复"),
    "robot": ("ITEM_PICKED", "ROBOT_OFFLINE", S.CONNECTION_LOST, "Robot offline", "机器人连接中断"),
    "safety": ("ITEM_PICKED", "SAFETY_STOP", S.SAFETY_STOP, "SAFETY STOP", "模拟急停 · 等待恢复"),
    "cancel": ("ITEM_PICKED", "TASK_CANCELLED", S.CANCELLED, "Task cancelled", "模拟任务取消"),
    "restart": ("", "ENGINE_INTERRUPTED", S.CONNECTION_LOST, "Task interrupted", "服务重启 · 等待恢复"),
}


def idle():
    return dict(order=None, stage="IDLE", status="IDLE", completed=0, remaining=0,
                phase="", visited=[], milestones=[], current="", parsed=False, request="", index=0,
                delivered=False, fault="", failure="none", cursor=0, interval=1.5,
                message=dict(en="Waiting for customer", zh="等待顾客下单"))


class MissionManager:
    def __init__(self, state):
        self.state = state

    def begin(self, demo, order):
        self.state.update(idle())
        self.state.update(order=order, status="RUNNING", remaining=order["total_quantity"],
                          failure=demo.failure, interval=demo.interval)

    def step(self):
        m = self.state
        pos = m["cursor"] - len(INTRO)
        if pos < 0:
            return INTRO[m["cursor"]], 0
        total = m["order"]["total_quantity"]
        group = SINGLE if total == 1 else BASKET
        index, offset = divmod(pos, len(group))
        if index < total:
            return group[offset], index+1
        if total > 1 and offset == 0:
            return FINAL, 0
        event = "ITEM_DELIVERED" if total == 1 else "BASKET_DELIVERED"
        return Step(event, S.COMPLETED, "VERIFY", "Mission complete", "交付成功 · 任务完成"), 0

    def interrupt(self, kind, reason=None):
        _, event, stage, en, zh = FAULTS[kind]
        self.state.update(status=stage.value, stage=stage.value, failure="none",
                          fault="" if kind == "cancel" else kind,
                          message=dict(en=en, zh=reason or zh))
        return event

    def resume(self):
        m = self.state
        if not m["fault"]:
            raise ValueError("No interrupted task")
        # Retry the interrupted step, except when only the result check is outstanding.
        retry_cursor = m["cursor"] if m["fault"] in ("restart", "verify") else max(0, m["cursor"]-1)
        m.update(status="RUNNING", stage="RECOVERING", fault="", cursor=retry_cursor,
                 message=dict(en="Recovering", zh="已收到恢复事件"))
        return "TASK_RECOVERING"

    def advance(self, catalog):
        m = self.state
        if m["status"] != "RUNNING":
            raise ValueError("Task is not running")
        step, index = self.step()
        failure = m["failure"]
        if failure in FAULTS and FAULTS[failure][0] == step.event:
            # On a longer order demonstrate retention of a successful first unit.
            if failure not in ("pick", "place") or index == min(2, m["order"]["total_quantity"]):
                return self.interrupt(failure)
        order = m["order"]
        # Only record milestones after receiving their corresponding events.
        if order["total_quantity"] == 1:
            label = {"ORDER_PARSED": "ORDER", "ITEM_PICK_STARTED": "PICK",
                     "ITEM_PICKED": "MOVE", "HANDOVER_STARTED": "HANDOVER",
                     "ITEM_DELIVERED": "COMPLETE"}.get(step.event)
            if label and label not in m.setdefault("milestones", []):
                m["milestones"].append(label)
        if step.event == "ASR_RESULT":
            parts = [str(line["quantity"])+" 个"+catalog[line["item_id"]]["name_zh"] for line in order["items"]]
            m["request"] = "请给我" + "、".join(parts)
        if step.event == "ORDER_PARSED":
            m["parsed"] = True
        if step.event in ("ITEM_DELIVERED", "ITEM_PLACED"):
            m["completed"] += 1
            m["remaining"] -= 1
        if step.stage == S.COMPLETED:
            m.update(delivered=True, status="COMPLETED")
        if step.phase and step.phase not in m["visited"]:
            m["visited"].append(step.phase)
        m.update(stage=step.stage.value, phase=step.phase, cursor=m["cursor"]+1,
                 current="", index=index, message=dict(en=step.en, zh=step.zh))
        if index:
            for line in order["items"]:
                index -= line["quantity"]
                if index <= 0:
                    m["current"] = line["item_id"]
                    break
        return step.event
