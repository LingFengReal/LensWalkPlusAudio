from __future__ import annotations

import json
import math
import re
from typing import List, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

CATEGORIES = (
    "TEMPORAL_SHIFT", "LIP_SYNC", "VOICE_IDENTITY", "VOLUME_FLUCTUATION",
    "SEMANTIC_DIVERGENCE", "BACKGROUND_CONFLICT", "EMOTION_MISMATCH", "BACKGROUND_SOUND",
)
Category = Literal[
    "TEMPORAL_SHIFT", "LIP_SYNC", "VOICE_IDENTITY", "VOLUME_FLUCTUATION",
    "SEMANTIC_DIVERGENCE", "BACKGROUND_CONFLICT", "EMOTION_MISMATCH", "BACKGROUND_SOUND",
]


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    start_sec: float = Field(ge=0)
    end_sec: float = Field(gt=0)
    category: Category
    visual_evidence: str = Field(min_length=1)
    audio_evidence: str = Field(min_length=1)
    explanation: str = Field(min_length=1)

    @model_validator(mode="after")
    def ordered(self):
        if self.end_sec <= self.start_sec:
            raise ValueError("event end must follow start")
        return self


class Prediction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    has_conflict: StrictBool
    events: List[Event]

    @model_validator(mode="after")
    def consistent(self):
        if self.has_conflict != bool(self.events):
            raise ValueError("has_conflict must agree with events")
        return self


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["ok", "insufficient_evidence"] = "ok"
    prediction: Prediction | None = None
    stop_reason: str = ""

    @model_validator(mode="after")
    def complete(self):
        if self.status == "ok" and self.prediction is None:
            raise ValueError("an ok answer requires a prediction")
        if self.status != "ok" and self.prediction is not None:
            raise ValueError("abstentions must not encode a normal/conflict prediction")
        return self


def json_object(text: str) -> dict:
    """Accept JSON or one JSON code fence, never mine JSON from reasoning."""
    text = text.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    if match:
        text = match.group(1)
    value = json.loads(text, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def parse_answer(value: str | dict, duration: float) -> Answer:
    value = json_object(value) if isinstance(value, str) else value
    if "has_conflict" in value:
        value = {"prediction": value}
    answer = Answer.model_validate(value)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("invalid media duration")
    if answer.prediction:
        for event in answer.prediction.events:
            if event.end_sec > duration + 1e-6:
                raise ValueError("event exceeds media duration")
    return answer
