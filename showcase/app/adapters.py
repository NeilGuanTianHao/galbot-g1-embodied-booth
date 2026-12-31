"""Offline boundaries. No transport or device dependencies."""
from typing import Literal

AudioSignal = Literal["AUDIO_INPUT_STARTED", "AUDIO_INPUT_RECEIVED", "ASR_PROCESSING",
                      "ASR_RESULT", "ORDER_PARSING", "ORDER_PARSED", "TTS_STARTED",
                      "TTS_COMPLETED", "AUDIO_OUTPUT_COMPLETED", "AUDIO_SERVICE_ERROR"]
VideoStatus = Literal["NOT_CONFIGURED", "CONNECTING", "LIVE", "OFFLINE", "DEGRADED", "ERROR"]


class AudioAdapter:
    def __init__(self, config):
        self.config = config

    def status(self, fault):
        return "OFFLINE" if fault == "audio" else self.config["status"]


class VideoAdapter:
    @staticmethod
    def public(camera, offline_id):
        result = dict(camera)
        result["configured"] = bool(result.pop("endpoint"))
        result["endpoint"] = ""
        if result["id"] == offline_id:
            result["status"] = "OFFLINE"
        return result
