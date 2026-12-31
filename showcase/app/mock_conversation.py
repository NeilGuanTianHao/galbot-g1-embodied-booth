"""Explicit mock speech fixtures and the text passed to the mock TTS boundary."""
from typing import Literal
from uuid import uuid4

from pydantic import Field

from .conversation import ASR, TTS, VoiceStatus
from .models import Input


class Playback(Input):
    scenario: Literal["A","B","C","D","E","F","G","H","I"]
    interval: float = Field(default=1, ge=0.1, le=10, allow_inf_nan=False)


class MockTurn:
    def __init__(self, transcript, reply, incoming, outgoing, turn_id=None):
        self.turn = turn_id or uuid4().hex
        self.transcript, self.response_text = transcript, reply
        self.incoming, self.outgoing = incoming, outgoing

    def asr(self, partial=False):
        return ASR(turn_id=self.turn, message_id=self.turn+"-asr", detected_language=self.incoming,
                   transcript=self.transcript[:max(1,len(self.transcript)//2)] if partial else self.transcript,
                   status="PARTIAL" if partial else "FINAL")

    def tts(self, phase):
        return TTS(turn_id=self.turn, message_id=self.turn+"-tts", response_text=self.response_text,
                   output_language=self.outgoing, tts_status=phase)


def order_turn(mission):
    order = mission["order"]
    count = order["total_quantity"]
    reply = ("好的，我会把玩偶直接递给您。" if count == 1 else
             f"好的，我会把这 {count} 个玩偶装进大篮子，再递给您。")
    return MockTurn(mission["request"], reply, "zh-CN", "zh-CN", order["task_id"])


def mission_observation(event, mission):
    states = {"AUDIO_INPUT_STARTED":"LISTENING", "AUDIO_INPUT_RECEIVED":"TRANSCRIBING",
              "ASR_PROCESSING":"TRANSCRIBING", "ORDER_PARSING":"GENERATING_RESPONSE",
              "AUDIO_SERVICE_ERROR":"ERROR", "PARSE_ERROR":"ERROR", "TASK_CANCELLED":"IDLE"}
    if event in states:
        return VoiceStatus(status=states[event])
    if event == "ASR_RESULT":
        return order_turn(mission).asr()
    phases = {"ORDER_PARSED":"READY", "TTS_STARTED":"SPEAKING", "TTS_COMPLETED":"COMPLETED"}
    if event in phases:
        return order_turn(mission).tts(phases[event])


def playback(scenario):
    zh, en = "zh-CN", "en-US"
    pairs = {
        "A": ("我想要两个熊猫玩偶。", "Sure! I'll get two panda plush toys for you.", zh, en),
        "B": ("Could I have a teddy bear?", "当然可以，我来为您取一只小熊。", en, zh),
        "C": ("我想要一只小兔子。", "好的，我来为您拿一只小兔子。", zh, zh),
        "D": ("Can I have two plush bears?", "Of course. I'll put both bears in the basket.", en, en),
    }
    turns = [
        ("你好，今天有哪些玩偶？", "We have pandas, bears and rabbits.", zh, en),
        ("我想要一只熊猫。", "One panda. Anything else?", zh, en),
        ("再加一只小熊，谢谢。", "Sure! I'll put both toys in the basket.", zh, en),
    ] if scenario == "E" else [pairs.get(scenario, pairs["A"])]
    for sample in turns:
        turn = MockTurn(*sample)
        yield VoiceStatus(status="LISTENING")
        yield VoiceStatus(status="TRANSCRIBING")
        if scenario == "I":
            yield VoiceStatus(status="ERROR")
            return
        if scenario == "F":
            yield turn.asr(partial=True)
        yield turn.asr()
        yield VoiceStatus(status="GENERATING_RESPONSE")
        if scenario == "G":
            yield None
            yield None
        yield turn.tts("READY")
        yield turn.tts("SPEAKING")
        if scenario == "H":
            yield None
            yield None
        yield turn.tts("COMPLETED")
