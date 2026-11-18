"""Atomic reservations; repeats and retries cost media again. No media cache."""
from __future__ import annotations

from dataclasses import dataclass
import threading


class BudgetExceeded(RuntimeError):
    pass


def merge_intervals(intervals):
    merged = []
    for start, stop in sorted(intervals):
        if merged and start <= merged[-1][1] + 1e-9:
            merged[-1][1] = max(stop, merged[-1][1])
        else:
            merged.append([start, stop])
    return merged


def union_seconds(intervals):
    return sum(end-start for start, end in merge_intervals(intervals))


@dataclass(frozen=True)
class Limits:
    frames: int = 256
    audio_seconds: float = 256.0
    observer_calls: int = 32

    def __post_init__(self):
        import math
        if self.frames < 1 or self.observer_calls < 1 or not math.isfinite(self.audio_seconds) or self.audio_seconds < 0:
            raise ValueError("invalid evidence budget")


class Ledger:
    def __init__(self, limits: Limits):
        self.limits = limits
        self.lock = threading.RLock()
        self.frames = 0
        self.audio_seconds = 0.0
        self.calls = 0
        self.reserved = [0, 0.0, 0]
        self.frame_pts = set()
        self.audio_intervals = []
        self.input_tokens = 0
        self.output_tokens = 0
        self.failures = 0
        self.retries = 0
        self.planner_calls = 0
        self.tool_calls = 0
        self.confirmed_calls = 0
        self.confirmed_frames = 0
        self.confirmed_audio_seconds = 0.0
        self.processor_image_patches = 0
        self.successful_calls = 0

    def reserve(self, frames: int, audio_seconds: float, calls: int):
        with self.lock:
            request = (frames, audio_seconds, calls)
            actual = (self.frames, self.audio_seconds, self.calls)
            limits = (self.limits.frames, self.limits.audio_seconds, self.limits.observer_calls)
            if any(a + r + q > limit + 1e-6 for a, r, q, limit in zip(actual, self.reserved, request, limits)):
                raise BudgetExceeded("requested evidence exceeds remaining frame/audio/call budget")
            self.reserved = [a + b for a, b in zip(self.reserved, request)]
            return request

    def release(self, reservation):
        with self.lock:
            self.reserved = [a - b for a, b in zip(self.reserved, reservation)]

    def charge(self, media):
        """Charge at submission, including failed/ambiguous HTTP requests."""
        with self.lock:
            self.frames += len(media.frames)
            self.audio_seconds += media.audio_seconds
            self.calls += 1
            self.frame_pts.update(round(f["pts_sec"], 9) for f in media.frames)
            if media.audio_seconds:
                self.audio_intervals.append((media.start_sec, media.end_sec))

    def usage(self, usage):
        with self.lock:
            self.input_tokens += int((usage or {}).get("prompt_tokens", 0) or 0)
            self.output_tokens += int((usage or {}).get("completion_tokens", 0) or 0)

    def confirm(self, media, result, *, successful=True):
        with self.lock:
            self.successful_calls += int(successful)
            if result.get("server_input_confirmed"):
                self.confirmed_calls += 1
                self.confirmed_frames += len(media.frames)
                self.confirmed_audio_seconds += media.audio_seconds
                audit = result.get("raw_response", {}).get("input_audit", {})
                self.processor_image_patches += int(audit.get("processor_image_patches", 0))

    def snapshot(self):
        with self.lock:
            return {"sampled_frames_count": self.frames, "unique_frames_count": len(self.frame_pts),
                    "audio_seconds": self.audio_seconds,
                    "unique_audio_seconds": union_seconds(self.audio_intervals),
                    "observer_calls": self.calls, "planner_calls": self.planner_calls,
                    "tool_calls": self.tool_calls, "input_tokens": self.input_tokens,
                    "output_tokens": self.output_tokens, "failures": self.failures,
                    "retries": self.retries, "reserved": list(self.reserved),
                    "successful_observer_calls": self.successful_calls,
                    "confirmed_frames_count": self.confirmed_frames,
                    "confirmed_audio_seconds": self.confirmed_audio_seconds,
                    "unconfirmed_submissions": self.calls-self.confirmed_calls,
                    "processor_image_patches": self.processor_image_patches,
                    "accounting": "submitted media, including failed requests and retries; no cache"}
