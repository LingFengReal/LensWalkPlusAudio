"""CPU-only prepared-media contract used by the local MiniCPM server."""
from __future__ import annotations

import base64
import io
import math
import wave

import numpy as np
from PIL import Image


class AuditedProcessor:
    """Measure the processor's actual input and reject silent context truncation."""
    def __init__(self, processor, max_length=8192):
        self.processor = processor
        self.max_length = max_length
        self.audit = {}

    def __getattr__(self, name):
        return getattr(self.processor, name)

    def __call__(self, *args, **kwargs):
        kwargs["max_length"] = None
        result = self.processor(*args, **kwargs)
        length = int(result["input_ids"].shape[-1])
        self.audit["processor_input_tokens"] = length
        self.audit["processor_image_patches"] = sum(len(group) for group in result.get("pixel_values", []))
        self.audit["processor_audio_tokens"] = sum(int((bounds[:, 1]-bounds[:, 0]).sum())
                                                   for bounds in result.get("audio_bounds", []))
        if length > self.max_length:
            raise ValueError("prepared media exceeds model input context; reduce frames/window/prompt")
        return result


def prepare_media(req):
    start, end = float(req.start_sec), float(req.end_sec)
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end and end-start <= 16+1e-6):
        raise ValueError("prepared media must span at most 16 seconds")
    if not 1 <= len(req.frames) <= 64:
        raise ValueError("provide 1 to 64 explicitly sampled frames")
    frames = []
    last = float("-inf")
    for frame in req.frames:
        pts = float(frame["pts_sec"])
        visible_pts = float(frame.get("visible_start_sec", pts))
        if not (start-1e-9 <= visible_pts < end and pts > last and pts <= visible_pts+1e-9):
            raise ValueError("frame PTS must increase within the requested window")
        last = pts
        prefix = "data:image/jpeg;base64,"
        if not frame["image_url"].startswith(prefix):
            raise ValueError("expected a prepared JPEG data URL")
        with Image.open(io.BytesIO(base64.b64decode(frame["image_url"][len(prefix):], validate=True))) as image:
            if max(image.size) > 2048:
                raise ValueError("prepared image exceeds size limit")
            frames.append((visible_pts, image.convert("RGB")))
    waveform = None
    if req.mode == "av":
        if not req.audio_wav_base64:
            raise ValueError("AV mode requires original waveform")
        with wave.open(io.BytesIO(base64.b64decode(req.audio_wav_base64, validate=True))) as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                raise ValueError("expected mono 16-bit 16 kHz WAV")
            waveform = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32)/32768
        if len(waveform) != round((end-start)*16000):
            raise ValueError("audio duration does not match the common time window")
    elif req.mode != "video" or req.audio_wav_base64:
        raise ValueError("prepared frames support video or AV modes; video must omit audio")
    content, chunks, windows = [], [], []

    def append_audio(left, right):
        lo, hi = round((left-start)*16000), round((right-start)*16000)
        if waveform is not None and hi > lo:
            chunk = waveform[lo:hi]
            content.extend([f"Audio [{left:.6f}, {right:.6f}] seconds:", chunk])
            chunks.append(chunk)
            windows.append([left, right])

    append_audio(start, frames[0][0])
    for index, (pts, image) in enumerate(frames):
        source_pts = float(req.frames[index]["pts_sec"])
        content.extend([f"Video frame with source PTS {source_pts:.6f}s, visible in this window at {pts:.6f}s:", image])
        append_audio(pts, frames[index+1][0] if index+1 < len(frames) else end)
    content.append(req.prompt)
    audio_samples = sum(chunk.size for chunk in chunks)
    audit = {"mode": req.mode, "images": len(frames), "audio_chunks": len(chunks),
             "audio_samples": audio_samples, "audio_sample_rate": 16000 if chunks else None,
             "frame_timestamps_seconds": [f["pts_sec"] for f in req.frames], "audio_windows_seconds": windows,
             "audio_rms": float(np.sqrt(np.mean(waveform.astype(np.float64)**2))) if waveform is not None else None,
             "prepared_media": True, "source_audit": req.input_audit}
    return content, audit
