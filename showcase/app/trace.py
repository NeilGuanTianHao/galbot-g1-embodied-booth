"""Public mock decision trace. No SDK, actuators, speech inference or sensor claims."""
from typing import Literal
from pydantic import Field
from .models import Demo, Input
from .mission import SINGLE, BASKET, FINAL
from .mock_conversation import MockTurn, mission_observation
from .conversation import ASR


class Showcase(Input):
    scenario: Literal["A", "B", "C", "D", "E", "F", "G", "H"]
    interval: float = Field(default=1.5, ge=0.1, le=30)

    def demo(self):
        quantities = {"A": [2], "B": [2, 1], "C": [1], "D": [2, 1],
                      "E": [1], "F": [1], "G": [1], "H": [1, 1]}
        items = [dict(item_id=f"ITEM_{i:02}", quantity=q)
                 for i, q in enumerate(quantities[self.scenario], 1)]
        return Demo(items=items, interval=self.interval,
                    failure={"E": "parse", "F": "pick", "G": "verify"}.get(self.scenario, "none"))


# Scripted recognition and the exact text submitted to mock TTS.
SCRIPTS = {
    "A": ("我要两个熊猫玩偶。", "I'll put two panda toys in the large basket.", "zh-CN", "en-US"),
    "B": ("I want two panda toys and one rabbit toy.", "好的，我会把两个熊猫玩偶和一个兔子玩偶装进大篮子。", "en-US", "zh-CN"),
    "E": ("我想要那个。", "", "zh-CN", "zh-CN"),
    "H": ("一只熊猫，再加一只兔子。", "One panda and one rabbit. I'll bring them in the basket.", "zh-CN", "en-US"),
}
NAMES = {"ITEM_01": ("Panda", "熊猫玩偶"), "ITEM_02": ("Rabbit", "兔子玩偶")}


def new_trace(order, scenario):
    task = order["task_id"]
    return dict(task_id=task, turn_id=task.replace("TASK-", "TURN-")+("-02" if scenario == "H" else "-01") if scenario else task,
                scenario=scenario, mode="MOCK", sequence=0, phase=None, stages={},
                perception={}, intent=None, decision=None, plan=None, robot=None,
                checks={}, result=None, plan_status=None)


class ConversationAdapter:
    @staticmethod
    def prelude(trace):
        turn = MockTurn("有哪些玩偶？", "We have pandas and rabbits.", "zh-CN", "en-US",
                        trace["turn_id"][:-2]+"01")
        yield turn.asr()
        for status in ("READY", "SPEAKING", "COMPLETED"):
            yield turn.tts(status)

    @staticmethod
    def observation(event, m, trace):
        script = SCRIPTS.get(trace.get("scenario"))
        if not script:
            observation = mission_observation(event, m)
            if observation and hasattr(observation, "message_id") and trace["scenario"]:
                suffix = "-asr" if isinstance(observation, ASR) else "-tts"
                return observation.model_copy(update=dict(turn_id=trace["turn_id"],
                                                          message_id=trace["turn_id"]+suffix))
            return observation
        turn = MockTurn(*script, turn_id=trace["turn_id"])
        if event == "ASR_RESULT":
            m["request"] = turn.transcript
            return turn.asr()
        phases = {"ORDER_PARSED": "READY", "TTS_STARTED": "SPEAKING", "TTS_COMPLETED": "COMPLETED"}
        if event in phases and turn.response_text:
            return turn.tts(phases[event])
        return mission_observation(event, m)


def stage(name, status, **extra):
    return ("AI_STAGE_UPDATED", "ai_decision", dict(phase=name, state=status, **extra))


class DecisionAdapter:
    @staticmethod
    def parsed(order, catalog, scenario):
        items = []
        for line in order["items"]:
            item_id = line["item_id"]
            product = catalog[item_id]
            en, zh = NAMES[item_id] if scenario in SCRIPTS and item_id in NAMES else (
                product["name_en"], product["name_zh"])
            items.append(dict(**line, name_en=en, name_zh=zh, tray_id=product["tray_id"]))
        return dict(intent="ORDER_ITEMS", items=items, total=order["total_quantity"],
                    fixture_names=scenario in SCRIPTS)

    @staticmethod
    def decision(order):
        return dict(strategy=order["fulfillment_mode"],
                    reason="MULTIPLE_ITEMS" if order["total_quantity"] > 1 else "ONE_ITEM")

    @staticmethod
    def plan(order):
        # Compact run-length form. Never allocate one object per requested piece.
        count = order["total_quantity"]
        group = SINGLE if count == 1 else BASKET
        cycle = [step.stage.value for step in group if step.event != "RETURN_COMPLETED"]
        return dict(cycle=cycle, repeat=count, final=FINAL.stage.value if count > 1 else None,
                    items=order["items"])

    def events(self, event, m, trace, catalog, speech):
        if event == "AUDIO_INPUT_STARTED":
            yield stage("PERCEPTION", "RUNNING")
        elif event == "AUDIO_INPUT_RECEIVED":
            yield stage("PERCEPTION", "RUNNING", audio=True)
        elif event == "ASR_RESULT":
            if isinstance(speech, ASR):
                yield stage("PERCEPTION", "DONE", asr=speech.status,
                            language=speech.detected_language)
            yield stage("UNDERSTANDING", "RUNNING")
        elif event == "AUDIO_SERVICE_ERROR":
            yield stage("PERCEPTION", "FAILED")
        elif event == "PARSE_ERROR":
            yield stage("UNDERSTANDING", "FAILED")
        elif event == "ORDER_PARSED":
            yield "INTENT_PARSED", "order_parser", self.parsed(m["order"], catalog, trace["scenario"])
            yield stage("UNDERSTANDING", "DONE")
            yield "DECISION_SUMMARY_CREATED", "ai_decision", self.decision(m["order"])
            yield stage("DECISION", "DONE")
        elif event == "TASK_PLANNED":
            yield "TASK_PLAN_CREATED", "task_planner", self.plan(m["order"])
            yield stage("PLANNING", "DONE")


# Each pair explicitly identifies what the mock acknowledgement completed and
# what motion the simulator reports starting. No reference to the plan.
PICK, MOVE, PLACE, RETURN, GIVE, GIVE_BASKET = (
    "PICKING_FROM_TRAY", "MOVING_TO_RIGHT_TABLE", "PLACING_ITEM_IN_BASKET",
    "RETURNING_TO_PICKUP_POSITION", "HANDING_OVER_ITEM", "HANDING_OVER_LARGE_BASKET")
TRANSITIONS = {
    "ITEM_PICK_STARTED": (None, PICK), "ITEM_PICKED": (PICK, MOVE),
    "PLACE_STARTED": (MOVE, PLACE), "ITEM_PLACED": (PLACE, RETURN),
    "RETURN_COMPLETED": (RETURN, None), "HANDOVER_STARTED": (MOVE, GIVE),
    "BASKET_HANDOVER_STARTED": (None, GIVE_BASKET),
    "BASKET_DELIVERED": (GIVE_BASKET, None), "ITEM_DELIVERED": (GIVE, None),
    "VERIFICATION_FAILED": (GIVE, None),
}
CHECKS = {PICK: "PICK", PLACE: "PLACE", GIVE: "HANDOVER", GIVE_BASKET: "HANDOVER"}


class RobotFeedbackAdapter:
    def events(self, event, m, trace, catalog):
        prev = trace.get("robot")
        if event in ("PICK_FAILED", "PLACE_FAILED", "TASK_CANCELLED", "SOCKET_LOST",
                     "ROBOT_OFFLINE", "SAFETY_STOP", "ENGINE_INTERRUPTED"):
            failed = event in ("PICK_FAILED", "PLACE_FAILED")
            if prev and prev["status"] == "RUNNING":
                state = "FAILED" if failed else "CANCELLED" if event == "TASK_CANCELLED" else "PAUSED"
                yield ("ROBOT_ACTION_FAILED" if failed else "ROBOT_ACTION_FEEDBACK",
                       "robot_feedback", {**prev, "status": state, "cause": event})
                if failed:
                    yield "VERIFICATION_RESULT", "mock_checker", dict(
                        kind=CHECKS[prev["action"]], item_index=prev["item_index"], result="FAILED",
                        completed=m["completed"], remaining=m["remaining"])
                yield stage("EXECUTION", state)
            if trace.get("plan"):
                yield "TASK_PLAN_UPDATED", "task_planner", dict(status=m["status"])
            return
        if event not in TRANSITIONS:
            return
        done, start = TRANSITIONS[event]
        if done and prev and prev["action"] == done:
            if prev["status"] != "ACTION_COMPLETED":
                yield "ROBOT_ACTION_COMPLETED", "robot_feedback", {
                    **prev, "status": "ACTION_COMPLETED", "completed": m["completed"],
                    "remaining": m["remaining"]}
            if done in CHECKS:
                failed = event == "VERIFICATION_FAILED"
                yield "VERIFICATION_RESULT", "mock_checker", dict(
                    kind=CHECKS[done], item_index=prev["item_index"],
                    result="FAILED" if failed else "MOCK_PASS", completed=m["completed"], remaining=m["remaining"])
        if start:
            index = m["index"]
            retry = prev and prev["action"] == start and prev["item_index"] == index
            data = dict(action=start, item_id=m["current"], item_index=index,
                        tray_id=catalog.get(m["current"], {}).get("tray_id", ""),
                        step=prev["step"] if retry else (prev["step"] if prev else 0)+1,
                        completed=m["completed"], remaining=m["remaining"])
            yield "ROBOT_ACTION_FEEDBACK", "robot_feedback", dict(**data, status="COMMAND_ACCEPTED")
            yield "ROBOT_ACTION_STARTED", "robot_feedback", dict(**data, status="RUNNING")
            yield stage("EXECUTION", "RUNNING")
            yield "TASK_PLAN_UPDATED", "task_planner", dict(status="RUNNING", **data)
        if event in ("ITEM_DELIVERED", "BASKET_DELIVERED", "VERIFICATION_FAILED"):
            failed = event == "VERIFICATION_FAILED"
            yield stage("EXECUTION", "DONE")
            yield stage("VERIFICATION", "FAILED" if failed else "DONE")
            yield "TASK_PLAN_UPDATED", "task_planner", dict(status=m["status"])


def apply_event(trace, record):
    """Consume a serialized, sequenced transition once, scoped to its task and turn."""
    if (record["sequence"] <= trace["sequence"] or record["task_id"] != trace["task_id"]
            or record["turn_id"] != trace["turn_id"] or record["mode"] != "MOCK"):
        return False
    event, p = record["event_type"], record["payload"]
    if event == "AI_STAGE_UPDATED":
        name = p["phase"]
        trace["phase"] = name
        trace["stages"][name] = p["state"]
        if name == "PERCEPTION":
            trace["perception"].update({k:p[k] for k in ("audio", "language", "asr") if k in p})
    elif event == "INTENT_PARSED":
        trace["intent"] = p
    elif event == "DECISION_SUMMARY_CREATED":
        trace["decision"] = p
    elif event == "TASK_PLAN_CREATED":
        trace["plan"] = p
    elif event == "TASK_PLAN_UPDATED":
        trace["plan_status"] = p["status"]
    elif event.startswith("ROBOT_ACTION_"):
        if event == "ROBOT_ACTION_STARTED":
            if p["action"] == PICK:
                trace["checks"].clear()
            elif p["action"] == PLACE:
                trace["checks"].pop("PLACE", None)
        trace["robot"] = p
    elif event == "VERIFICATION_RESULT":
        trace["checks"][p["kind"]] = p
        if trace["robot"]:
            trace["robot"] = dict(trace["robot"], completed=p["completed"], remaining=p["remaining"])
        if p["kind"] == "HANDOVER":
            trace["result"] = p["result"]
    else:
        return False
    trace.update(sequence=record["sequence"], updated_at=record["timestamp"])
    return True


def unit_window(m, trace, catalog):
    """Bound the number of display rows even for a very large custom order."""
    if not m["parsed"] or not m["order"]:
        return []
    robot = (trace or {}).get("robot") or {}
    count = m["order"]["total_quantity"]
    start = max(1, min(count-2, (robot.get("item_index") or m["completed"] or 1)-1))
    entries = []
    end = 0
    for line in m["order"]["items"]:
        code = line["item_id"]
        first = max(start, end+1)
        end += line["quantity"]
        for i in range(first, min(end, start+2)+1):
            status = "PENDING"
            if i <= m["completed"]:
                status = "IN_BASKET" if count > 1 else "GIVEN"
            elif i == robot.get("item_index"):
                status = "CHECK_FAILED" if trace.get("result") == "FAILED" else robot["status"]
            entries.append(dict(item_index=i, item_id=code, tray_id=catalog[code]["tray_id"],
                                status=status))
        if end >= start+2:
            break
    return entries
