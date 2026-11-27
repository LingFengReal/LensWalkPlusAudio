"""CPU-only parsing for MiniCPM's visual QA Chat Completions endpoint.

Unlike AVID's synchronized /observe windows, QA images may span an entire
long video. Keep the original interleaved timestamp text, without inventing PTS.
"""
from __future__ import annotations

import base64
import io
import wave
import math
import hashlib
import numpy as np
from PIL import Image


def prepare_qa_messages(messages, max_images=128, allow_audio=False, audio_only=False):
    """Parse a QA Observer request.

    audio_only (AVDiag M1 "blind listening", opt-in, default off): the request must carry
    original audio and NO images. All existing modes keep their previous checks.
    """
    if audio_only and not allow_audio:
        raise ValueError("audio_only requires audio_qa")
    content = []
    image_count = 0
    text_chars = 0
    audio_windows = []
    audio_samples = 0
    for message in messages:
        if message.get("role") not in ("system", "user"):
            raise ValueError("Visual QA observer accepts system and user messages only")
        parts = message.get("content", "")
        if isinstance(parts, str):
            parts = [{"type": "text", "text": parts}]
        if not isinstance(parts, list):
            raise ValueError("Invalid message content")
        for part in parts:
            if part.get("type") == "text":
                text = part["text"]
                if not isinstance(text, str):
                    raise ValueError("Text content must be a string")
                content.append(text)
                text_chars += len(text)
            elif part.get("type") == "image_url":
                url = part["image_url"]["url"]
                if not url.startswith(("data:image/jpeg;base64,", "data:image/png;base64,")):
                    raise ValueError("Visual QA requires explicit JPEG/PNG data URLs")
                with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1], validate=True))) as image:
                    if max(image.size) > 2048:
                        raise ValueError("Question/frame image exceeds size limit")
                    content.append(image.convert("RGB"))
                image_count += 1
            elif part.get('type') == 'input_audio' and allow_audio:
                if part['input_audio']['format'] != 'wav':
                    raise ValueError('Audio QA requires PCM16 mono 16kHz WAV')
                raw = base64.b64decode(part['input_audio']['data'], validate=True)
                meta = part['audio_window']
                start, end = float(meta['start_sec']), float(meta['end_sec'])
                if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                    raise ValueError('Invalid original audio time window')
                with wave.open(io.BytesIO(raw)) as wav:
                    if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                        raise ValueError('Audio QA requires PCM16 mono 16kHz WAV')
                    count = wav.getnframes()
                    samples = np.frombuffer(wav.readframes(count), dtype='<i2').astype(np.float32)/32768
                if count != len(samples) or count != round((end-start)*16000) or count != meta['samples']:
                    raise ValueError('Original audio samples do not match their labelled duration')
                if audio_windows and start < audio_windows[-1]['end_sec']-1e-6:
                    raise ValueError('Audio windows must be ordered without overlaps')
                if meta.get('wav_sha256') != hashlib.sha256(raw).hexdigest():
                    raise ValueError('Audio WAV hash changed during transport')
                audio_samples += count
                audio_windows.append(meta)
                if audio_samples > 256000+2 or len(audio_windows) > 4:
                    raise ValueError('Audio QA budget is at most 16 seconds in four windows')
                content.append(samples)
            else:
                raise ValueError("Visual QA accepts text and images; raw audio is not enabled")
    if audio_only:
        if image_count:
            raise ValueError("Audio-only QA must not contain images")
    elif not 1 <= image_count <= max_images:
        raise ValueError(f"Visual QA requires 1 to {max_images} sampled images")
    if allow_audio and not audio_samples:
        raise ValueError('Audio QA requires original waveform input; visual fallback is forbidden')
    mode = "audio_only_qa" if audio_only else ("audio_visual_qa" if allow_audio else "visual_qa")
    return [{"role": "user", "content": content}], {
        "mode": mode, "images": image_count, "audio_samples": audio_samples,
        'audio_sample_rate': 16000 if audio_samples else None,
        'audio_windows': audio_windows,
        'audio_seconds': audio_samples/16000,
        "text_characters": text_chars,
        "timestamp_policy": "original interleaved prompt text; no synthetic frame PTS",
    }
