"""Session-scoped ASR/TTS observations. No microphone, model or speech transport."""
from collections.abc import AsyncIterable
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from .language_io import DetectedLanguage, OutputLanguage, canonical_language

Status = Literal["LISTENING", "TRANSCRIBING", "THINKING", "GENERATING_RESPONSE",
                 "SPEAKING", "IDLE", "ERROR"]
Identifier = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[\w.:-]+$")]
Language = Annotated[str, Field(pattern=r"^[A-Za-z0-9]+(-[A-Za-z0-9]+)*$", max_length=63)]


class EventClock:
    """Serialize local observations across backward wall-clock adjustments."""
    def __init__(self, read):
        self.read = read
        self.last = None

    def __call__(self):
        current = self.read()
        if self.last is not None and current <= self.last:
            current = self.last + timedelta(microseconds=1)
        self.last = current
        return current


# Explicit upstream timestamps bypass this default. Sequence remains authoritative.
now = EventClock(lambda: datetime.now(timezone.utc))


class Observation(BaseModel):
    # Never strip, translate, or normalize spoken content.
    model_config = ConfigDict(extra="forbid")
    timestamp: AwareDatetime = Field(default_factory=now)
    task_id: Identifier | None = None
    event_id: Identifier | None = None

    @field_validator("transcript", "response_text", check_fields=False)
    @classmethod
    def require_text(cls, value):
        if not value.strip() or "\x00" in value:
            raise ValueError("Speech text is required")
        return value


class ASR(Observation):
    turn_id: Identifier
    message_id: Identifier
    transcript: str
    detected_language: Language | None = None
    status: Literal["PARTIAL", "FINAL"]


class TTS(Observation):
    turn_id: Identifier
    message_id: Identifier
    response_text: str
    output_language: Language | None = None
    tts_status: Literal["READY", "SPEAKING", "COMPLETED", "FAILED"]


class VoiceStatus(Observation):
    turn_id: Identifier | None = None
    status: Status


SpeechEvent = ASR | TTS | VoiceStatus


@dataclass(frozen=True)
class SpeechFeed:
    """Optional trusted in-process event source. Clients cannot select provenance."""
    events: AsyncIterable[SpeechEvent]
    mock: bool = True


def new_session():
    return dict(session_id=uuid4().hex, status="IDLE", mock=True, messages=[], updated_at=None,
                seen={}, versions={})


class ConversationManager:
    def __init__(self, state):
        self.state = state
        self.state.setdefault("mock", True)

    def snapshot(self):
        return {k: self.state[k] for k in ("session_id", "messages", "status", "updated_at", "mock")}

    def reset(self):
        self.state.update(new_session())

    def apply(self, event: SpeechEvent, *, mock: bool = True):
        """Return only accepted message/status deltas. One logical message per role per turn."""
        s = self.state
        timestamp = event.timestamp.astimezone(timezone.utc).isoformat(timespec="microseconds")
        if event.event_id and event.event_id in s["seen"]:
            return {}
        changes = {}
        if isinstance(event, VoiceStatus):
            status = event.status
        else:
            user = isinstance(event, ASR)
            role = "user" if user else "assistant"
            phase = event.status if user else event.tts_status
            content = event.transcript if user else event.response_text
            language = canonical_language(event.detected_language if user else event.output_language)
            prior = next((m for m in s["messages"] if m["message_id"] == event.message_id), None)
            task_id = event.task_id or (prior or {}).get("task_id")
            if prior:
                if prior.get("task_id") != task_id:
                    raise ValueError("Conflicting task identity")
                if prior["turn_id"] != event.turn_id or prior["role"] != role or prior["mock"] != mock:
                    raise ValueError("Conflicting message identity")
                if timestamp < s["versions"][event.message_id]:
                    return {}
                if not user and (prior["content"] != content or prior["language"] != language):
                    raise ValueError("TTS text and language must match the submitted response")
                if user and prior["status"] == "FINAL":
                    return {}
                tts_steps = ("READY", "SPEAKING", "COMPLETED", "FAILED")
                if not user and prior["status"] in ("COMPLETED", "FAILED"):
                    return {}
                if not user and tts_steps.index(phase) <= tts_steps.index(prior["status"]):
                    return {}
                if phase == prior["status"] and content == prior["content"] and language == prior["language"]:
                    return {}
            elif any(m["turn_id"] == event.turn_id and m["role"] == role for m in s["messages"]):
                raise ValueError("Reuse the message ID for this turn")
            if not user and not any(
                m["turn_id"] == event.turn_id and m.get("task_id") == task_id and m["mock"] == mock and m["status"] == "FINAL"
                for m in s["messages"]
            ):
                raise ValueError("A reply requires the final input for this turn")

            message = dict(task_id=task_id, turn_id=event.turn_id, message_id=event.message_id, role=role,
                           content=content, language=language, status=phase, mock=mock,
                           source="asr" if user else "tts",
                           timestamp=prior["timestamp"] if prior else timestamp)
            if prior:
                prior.update(message)
            else:
                s["messages"].append(message)
                s["messages"].sort(key=lambda m: m["timestamp"])
            s["versions"][event.message_id] = timestamp
            changes["message"] = message
            if user:
                status = "TRANSCRIBING" if phase == "PARTIAL" else "THINKING"
                reading = DetectedLanguage(code=language, status="DETECTING" if phase == "PARTIAL" else "IDENTIFIED")
                changes["input_language"] = reading.reading()
            else:
                status = {"READY":"GENERATING_RESPONSE", "SPEAKING":"SPEAKING", "COMPLETED":"IDLE", "FAILED":"ERROR"}[phase]
                reading = OutputLanguage(code=language, status={"READY":"PREPARING", "FAILED":"ERROR"}.get(phase, phase))
                changes["output_language"] = reading.reading()
        if event.event_id:
            s["seen"][event.event_id] = True
        if timestamp >= (s["updated_at"] or ""):
            if s["status"] != status or s["mock"] != mock:
                changes["status"] = status
            if changes:
                s.update(status=status, updated_at=timestamp, mock=mock)
        else:
            # Late history is welcome, but never rewinds live channel indicators.
            changes.pop("input_language", None)
            changes.pop("output_language", None)
        return changes
