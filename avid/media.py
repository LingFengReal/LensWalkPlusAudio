"""PTS-based window decoding. Never align audio to the first video frame."""
from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
import subprocess
import wave

import av
import numpy as np


class MediaError(RuntimeError):
    pass


def probe(path: str | Path) -> dict:
    try:
        info = json.loads(subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
            stderr=subprocess.PIPE, timeout=30,
        ))
        fmt = info["format"]
        origin = float(fmt.get("start_time", 0))
        # format.duration can include a positive start offset (e.g. MPEG-TS).
        ends = [float(s.get("start_time", origin)) + float(s["duration"])
                for s in info["streams"] if s.get("duration") not in (None, "N/A")
                and s.get("codec_type") in ("audio", "video")]
        duration = max(ends) - origin if ends else float(fmt["duration"])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("invalid duration")
        if not any(s["codec_type"] == "video" for s in info["streams"]):
            raise ValueError("no video stream")
        return {"duration_sec": duration, "origin_sec": origin,
                "has_audio": any(s["codec_type"] == "audio" for s in info["streams"]),
                "streams": [{k: s.get(k) for k in ("codec_type", "codec_name", "start_time", "duration", "sample_rate", "channels", "time_base")}
                            for s in info["streams"] if s["codec_type"] in ("video", "audio")]}
    except (OSError, subprocess.SubprocessError, KeyError, ValueError) as exc:
        raise MediaError(f"media probe failed ({type(exc).__name__})") from exc


@dataclass
class MediaGroup:
    start_sec: float
    end_sec: float
    frames: list
    audio_wav: str | None
    sample_rate: int
    audio_samples: int
    audit: dict

    @property
    def audio_seconds(self):
        return self.audio_samples / self.sample_rate

    def payload(self):
        return {"start_sec": self.start_sec, "end_sec": self.end_sec,
                "frames": self.frames, "audio_wav_base64": self.audio_wav,
                "audio_sample_rate": self.sample_rate, "input_audit": self.audit}


class AVReader:
    def __init__(self, path, info=None):
        self.path = str(path)
        self.info = info or probe(path)

    def read(self, start: float, end: float, fps: float, max_frames: int, *, audio: bool, max_edge=512):
        if not all(math.isfinite(x) for x in (start, end, fps)) or not (0 <= start < end <= self.info["duration_sec"] + 1e-6):
            raise MediaError("invalid requested window")
        if fps <= 0 or max_frames < 1:
            raise MediaError("fps and max_frames must be positive")
        if audio and not self.info["has_audio"]:
            raise MediaError("audio stream is missing")
        origin = self.info["origin_sec"]
        requested_count = max(1, math.ceil((end-start)*fps - 1e-9))
        count = min(max_frames, requested_count)
        targets = start + np.arange(count) * ((end-start)/count if requested_count > max_frames else 1/fps)
        frames = []
        try:
            with av.open(self.path) as container:
                stream = container.streams.video[0]
                # Demuxers such as MPEG-TS can miss the initial keyframe when
                # seeking exactly to its timestamp. Preroll is decoded locally
                # and never exposed unless its display interval overlaps the window.
                container.seek(int(max(0, start+origin-1)/float(stream.time_base)), stream=stream, backward=True)
                target = 0
                preceding = None

                def encode_frame(frame, pts, visible_start=None):
                    image = frame.to_image()
                    image.thumbnail((max_edge, max_edge))
                    buf = io.BytesIO()
                    image.save(buf, format="JPEG", quality=90)
                    row = {"pts_sec": pts, "source_pts": frame.pts, "time_base": str(frame.time_base),
                           "image_url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}
                    if visible_start is not None:
                        row["visible_start_sec"] = visible_start
                        row["visible_end_sec"] = end
                    return row

                for frame in container.decode(stream):
                    if frame.pts is None:
                        raise MediaError("video frame has no PTS")
                    pts = float(frame.pts * frame.time_base) - origin
                    if pts < start - 1e-9:
                        preceding = (frame, pts)
                        continue
                    if pts >= end - 1e-9:
                        break
                    if pts + 1e-9 < targets[target]:
                        continue
                    frames.append(encode_frame(frame, pts))
                    # One source frame is sent once even when requested fps exceeds source fps.
                    while target < len(targets) and targets[target] <= pts + 1e-9:
                        target += 1
                    if target == len(targets):
                        break
                if not frames and preceding:
                    held, pts = preceding
                    display_duration = float(held.duration*held.time_base) if held.duration else 0
                    if pts+display_duration > start:
                        # A sub-frame tail still displays the preceding frame.
                        # Preserve its real PTS and explicitly clip its visibility.
                        frames.append(encode_frame(held, pts, start))
            if not frames:
                raise MediaError("no frames decoded inside requested window")
            sample_rate = 16000
            samples = np.zeros(round((end-start)*sample_rate), dtype=np.float32) if audio else np.zeros(0, dtype=np.float32)
            if audio and not len(samples):
                raise MediaError("window is shorter than one audio sample")
            available = []
            if audio:
                with av.open(self.path) as container:
                    stream = container.streams.audio[0]
                    stream_start = float((stream.start_time or 0)*stream.time_base)-origin
                    stream_end = (float((stream.start_time or 0)*stream.time_base)
                                  + float(stream.duration*stream.time_base) - origin) if stream.duration is not None else end
                    container.seek(int(max(0, start+origin-1)/float(stream.time_base)), stream=stream, backward=True)
                    resampler = av.AudioResampler(format="fltp", layout="mono", rate=sample_rate)

                    def copy_audio(frame):
                        if frame.pts is None:
                            raise MediaError("audio frame has no PTS")
                        pts = float(frame.pts * frame.time_base) - origin
                        data = frame.to_ndarray().reshape(-1)
                        dest = round((pts-start)*sample_rate)
                        lo, hi = max(0, dest), min(len(samples), dest+len(data), round((stream_end-start)*sample_rate))
                        if hi > lo:
                            samples[lo:hi] = data[lo-dest:hi-dest]
                            available.append([start+lo/sample_rate, start+hi/sample_rate])

                    for frame in container.decode(stream):
                        if frame.pts is None:
                            raise MediaError("audio frame has no PTS")
                        pts = float(frame.pts * frame.time_base)-origin
                        if pts >= end:
                            break
                        for resampled in resampler.resample(frame):
                            copy_audio(resampled)
                    for resampled in resampler.resample(None):
                        copy_audio(resampled)
                if not available and not (end <= stream_start or start >= stream_end):
                    raise MediaError("no audio samples decoded inside requested window")
            encoded = None
            if audio:
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(sample_rate)
                    wav.writeframes((np.clip(samples, -1, 1)*32767).astype("<i2").tobytes())
                encoded = base64.b64encode(buf.getvalue()).decode()
            from .budget import merge_intervals, union_seconds
            audit = {"modalities": ["video", "audio"] if audio else ["video"],
                     "requested_interval": [start, end], "timeline_origin_sec": origin,
                     "frames": len(frames), "frame_pts_sec": [f["pts_sec"] for f in frames],
                     "held_frame_visibility": [{k: f[k] for k in ("pts_sec", "visible_start_sec", "visible_end_sec")}
                                               for f in frames if "visible_start_sec" in f],
                     "audio_samples": len(samples), "audio_sample_rate": sample_rate if audio else None,
                     "audio_encoding": "mono PCM16 WAV, resampled to 16 kHz without gain normalization" if audio else None,
                     "audio_seconds": len(samples)/sample_rate,
                     "audio_available_intervals": merge_intervals(available),
                     "audio_content_available": bool(available),
                     "audio_padding_seconds": max(0, len(samples)/sample_rate-union_seconds(available)),
                     "stream_timing": self.info["streams"],
                     "timing_policy": "common container origin; original offsets retained; gaps padded, no stretch or alignment"}
            return MediaGroup(start, end, frames, encoded, sample_rate, len(samples), audit)
        except MediaError:
            raise
        except Exception as exc:
            # Do not return decoder exceptions containing label-bearing paths to the planner.
            raise MediaError(f"window decoding failed ({type(exc).__name__})") from exc
