"""Language telemetry only. No speech capture, synthesis or inference."""
import json
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, model_validator

from .models import Input

# The UI imports the same supported BCP 47 tag list.
_TAGS = json.loads((Path(__file__).parents[1] / "config/speech_languages.json").read_text())
_CANONICAL = {tag.lower(): tag for tag in _TAGS}


def canonical_language(code):
    return _CANONICAL.get(code.lower(), code) if code else None


class Channel(Input):
    code: str | None = Field(default=None, max_length=63, pattern=r"^[A-Za-z0-9]+(-[A-Za-z0-9]+)*$")

    def reading(self):
        status = self.status
        code = None
        if status in ("IDENTIFIED", "PREPARING", "SPEAKING", "COMPLETED"):
            if self.code:
                code = _CANONICAL.get(self.code.lower())
            if not code and (self.code or status != "PREPARING"):
                status = "UNKNOWN"
        return {"code": code, "status": status, "source": self.source}


class DetectedLanguage(Channel):
    status: Literal["WAITING_FOR_INPUT", "DETECTING", "IDENTIFIED", "UNKNOWN",
                    "ERROR", "NOT_CONFIGURED"]
    source: Literal["asr"] = "asr"


class OutputLanguage(Channel):
    status: Literal["WAITING_FOR_OUTPUT", "PREPARING", "SPEAKING", "COMPLETED",
                    "UNKNOWN", "ERROR", "NOT_CONFIGURED"]
    source: Literal["tts"] = "tts"


class LanguageUpdate(Input):
    """Partial audio event. Each supplied channel is a complete observation."""
    input_language: DetectedLanguage | None = Field(
        default=None, validation_alias=AliasChoices("detected_language", "input_language"))
    output_language: OutputLanguage | None = None

    @model_validator(mode="after")
    def require_observation(self):
        if not self.model_fields_set or any(getattr(self, key) is None for key in self.model_fields_set):
            raise ValueError("Provide an ASR or TTS observation")
        return self

    def changes(self):
        return {key: getattr(self, key).reading() for key in self.model_fields_set}


def unconfigured():
    return {
        "input_language": DetectedLanguage(status="NOT_CONFIGURED").reading(),
        "output_language": OutputLanguage(status="NOT_CONFIGURED").reading(),
    }
