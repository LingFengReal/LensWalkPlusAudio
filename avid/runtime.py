from __future__ import annotations

from dataclasses import dataclass
import math
import time

from .budget import Ledger
from .clients import BackendError
from .media import MediaError


@dataclass(frozen=True)
class Sampling:
    fps: float = 1.0
    frames_per_window: int = 8
    window_seconds: float = 8.0
    max_edge: int = 512
    retries: int = 0
    min_audio_window_seconds: float = 0.12

    def __post_init__(self):
        if not math.isfinite(self.fps) or not 0 < self.fps <= 30 or not math.isfinite(self.window_seconds) or not 0 < self.window_seconds <= 16:
            raise ValueError("fps must be in (0,30]; window_seconds in (0,16]")
        if not 1 <= self.frames_per_window <= 64 or self.max_edge < 16 or self.retries < 0:
            raise ValueError("invalid sampling limits")
        if not math.isfinite(self.min_audio_window_seconds) or not 0 < self.min_audio_window_seconds <= self.window_seconds:
            raise ValueError("minimum audio window must be positive and bounded by window_seconds")


class EvidenceRuntime:
    """Shared by B0/B1/B2/B3; serial requests and atomic whole-tool reservation."""
    def __init__(self, reader, client, ledger: Ledger, sampling: Sampling, *, audio=True):
        self.reader, self.client, self.ledger, self.sampling = reader, client, ledger, sampling
        self.audio = audio
        self.trace = []

    def _expand(self, name, args):
        cfg = self.sampling
        fps = float(args.get("fps") or cfg.fps)
        if not math.isfinite(fps) or not 0 < fps <= 30:
            raise ValueError("fps must be in (0,30]")
        cap = min(int(args.get("max_total_frames") or cfg.frames_per_window), cfg.frames_per_window)
        if cap < 1:
            raise ValueError("frame limit must be positive")
        if name in ("segment_observer", "segment_probe"):
            segments = [(args["interval"], fps)]
        elif name in ("scan_observer", "partitioned_parallel"):
            interval = args["global_interval"]
            s, e = interval["start_sec"], interval["end_sec"]
            num = args.get("num_slices")
            num = int(num) if num is not None else math.ceil((e-s)/float(args["slice_duration_sec"]))
            if not 1 <= num <= self.ledger.limits.observer_calls:
                raise ValueError("scan slice count exceeds call limit")
            width = (e-s)/num
            segments = [({"start_sec": s+i*width, "end_sec": s+(i+1)*width}, fps) for i in range(num)]
        elif name in ("stitched_observer", "stitched_probe"):
            # No hidden low-fps global context; every disjoint interval is observed separately.
            if args.get("global_interval") is not None:
                raise ValueError("AVID stitched accepts only explicit segments; use scan for global context")
            segments = [(seg["interval"], float(seg.get("fps") or fps)) for seg in args["segments"]]
        else:
            raise ValueError("unknown evidence tool")
        plan = []
        for interval, segment_fps in segments:
            if not math.isfinite(segment_fps) or not 0 < segment_fps <= 30:
                raise ValueError("invalid segment fps")
            start, end = float(interval["start_sec"]), float(interval["end_sec"])
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= self.reader.info["duration_sec"] + 1e-6):
                raise ValueError("invalid evidence window")
            while start < end - 1e-9:
                stop = min(end, start+cfg.window_seconds)
                count = min(cap, max(1, math.ceil((stop-start)*segment_fps - 1e-9)))
                actual_start, actual_stop = start, stop
                if self.audio and stop-start < cfg.min_audio_window_seconds-1e-9:
                    # MiniCPM's audio pooling needs >=0.1 s. Retain short tails by
                    # reading real neighboring context, never stretching/padding
                    # the waveform beyond the source timeline. Charge all of it.
                    minimum = cfg.min_audio_window_seconds
                    if self.reader.info["duration_sec"] < minimum:
                        raise MediaError("video is shorter than the observer's minimum audio context")
                    actual_start = max(0., stop-minimum)
                    actual_stop = max(stop, actual_start+minimum)
                    count = min(cap, max(1, math.ceil((actual_stop-actual_start)*segment_fps-1e-9)))
                plan.append((actual_start, actual_stop, segment_fps, count))
                if len(plan) > self.ledger.limits.observer_calls:
                    raise ValueError("expanded windows exceed observer call limit")
                start = stop
        if args.get("max_total_frames") is not None:
            total_cap = int(args["max_total_frames"])
            if total_cap < len(plan):
                raise ValueError("max_total_frames cannot supply one frame per expanded window")
            # Honor the tool's TOTAL frame cap, in addition to the per-window cap.
            per_window, extra = divmod(total_cap, len(plan))
            plan = [(s, e, f, min(n, per_window + (i < extra))) for i, (s, e, f, n) in enumerate(plan)]
        return plan

    def call(self, name, args):
        self.ledger.tool_calls += 1
        plan = self._expand(name, args)
        multiplier = self.sampling.retries + 1
        reservation = self.ledger.reserve(
            sum(p[3] for p in plan)*multiplier,
            sum(round((p[1]-p[0])*16000)/16000 for p in plan)*multiplier if self.audio else 0,
            len(plan)*multiplier,
        )
        observations = []
        started = time.perf_counter()
        try:
            for start, end, fps, count in plan:
                media = self.reader.read(start, end, fps, count, audio=self.audio, max_edge=self.sampling.max_edge)
                for attempt in range(multiplier):
                    self.ledger.charge(media)
                    if attempt:
                        self.ledger.retries += 1
                    entry = {"tool": name, "query": args.get("query", ""), "attempt": attempt,
                             "requested_tool_args": args,
                             "interval": {"start_sec": start, "end_sec": end}, "input_audit": media.audit}
                    t = time.perf_counter()
                    try:
                        result = self.client.observe(media, args.get("query", ""))
                        self.ledger.usage(result.get("usage"))
                        self.ledger.confirm(media, result)
                        entry.update(status="ok", **result)
                        evidence = result["evidence"]
                        observations.append({"interval": entry["interval"], "modalities": media.audit["modalities"],
                                             **evidence})
                        break
                    except BackendError as exc:
                        self.ledger.failures += 1
                        entry.update(status="model_error", error=str(exc))
                        if exc.response:
                            entry.update(exc.response)
                            self.ledger.usage(exc.response.get("usage"))
                            self.ledger.confirm(media, exc.response, successful=False)
                        if attempt+1 == multiplier:
                            raise
                    finally:
                        entry["latency_seconds"] = time.perf_counter()-t
                        self.trace.append(entry)
        finally:
            self.ledger.release(reservation)
        return {"observations": observations, "budget": self.ledger.snapshot(),
                "latency_seconds": time.perf_counter()-started}
