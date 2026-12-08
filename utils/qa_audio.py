"""Opt-in, bounded original-audio inputs for the three video QA observers."""
from functools import lru_cache
import base64
import hashlib
import json
import math
import os
from pathlib import Path

AUDIO_SYSTEM_PROMPT = """You are an audio-video evidence observer answering the user's query.
Use the supplied sampled frames AND original audio clips. In the observation,
separate [visual] and [audio] evidence and cite their original video timestamps.
Describe actually audible speech, music and sounds; do not invent transcripts.
Audio is sparsely sampled: only explicitly labelled audio windows were heard.
Do not infer silence or events in unsampled gaps, or confuse audio windows with
the timestamp bins attached to images. State uncertainty when evidence is weak.
Follow the requested JSON schema, including observation and subject_registry.
"""

# AVDiag M4 (source tags, opt-in via experiment.avdiag.source_tags): replaces AUDIO_SYSTEM_PROMPT for
# the audio-visual observers; selected in vcs/function/base_observer.py.
AUDIO_SYSTEM_PROMPT_SOURCE_TAGS = AUDIO_SYSTEM_PROMPT + """Tag EVERY [audio] statement with its source:
[heard] if you actually hear it in the supplied audio clips (add a confidence: high/medium/low);
[inferred-from-visual] if you only expect that sound from what is visible but cannot clearly hear it.
If a visible object or action that would make a sound is not audible, say so explicitly.
"""

# AVDiag M1 (blind listening): used only by vcs/function/audio_observer.py.
AUDIO_ONLY_SYSTEM_PROMPT = """You are an audio evidence observer answering the user's query.
You receive ONLY original audio clips and NO visual information. Never guess what the scene looks like.
Identify sound sources from acoustic properties (timbre, rhythm, pitch, onsets, speech content).
Quote actually audible speech; do not invent transcripts. Only the labelled audio windows were heard.
For each distinct sound, give its time window and up to 3 candidate sources with a confidence
(high/medium/low). If the sound is ambiguous or unclear, say so explicitly instead of guessing.
"""


def audio_policy():
    path = os.environ.get('LENSWALK_QA_PROFILE')
    if not path:
        return None
    profile = json.loads(Path(path).read_text())
    policy = profile.get('experiment', {}).get('audio', {})
    return policy if policy.get('enabled') else None


def contract_failure(message):
    path = os.environ.get('LENSWALK_QA_AUDIT')
    if path:
        target = Path(path).parent/'audio_contract_failure.json'
        target.write_text(json.dumps({'error': message})+'\n')


def select_windows(intervals):
    """Four centred <=4s clips along the union, merged without bridging gaps."""
    ranges = []
    for interval in intervals:
        if isinstance(interval, dict):
            start, end = interval['start_sec'], interval['end_sec']
        else:
            start, end = interval.start_sec, interval.end_sec
        start, end = float(start), float(end)
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise ValueError('Invalid audio observation interval')
        ranges.append((start, end))
    if not ranges:
        raise ValueError('Audio QA requires explicit observation intervals')

    def merge(rows):
        result = []
        for start, end in sorted(rows):
            if result and start <= result[-1][1]+1e-9:
                result[-1][1] = max(result[-1][1], end)
            else:
                result.append([start, end])
        return result

    ranges = merge(ranges)
    total = sum(end-start for start, end in ranges)
    windows = []
    for index in range(4):
        position = total*(index+0.5)/4
        for start, end in ranges:
            if position <= end-start+1e-9:
                length = min(4.0, end-start)
                left = max(start, min(end-length, start+position-length/2))
                windows.append((left, left+length))
                break
            position -= end-start
    return merge(windows)


@lru_cache(maxsize=64)
def media_info(path):
    from avid.media import probe
    return probe(path)


def audio_parts(video_path, intervals):
    """Decode original PTS-aligned waveforms; never fall back to visual-only."""
    from avid.media import AVReader
    info = media_info(str(video_path))
    if not info['has_audio']:
        raise ValueError('Audio QA source has no original audio stream')
    reader = AVReader(video_path, info=info)
    parts = [{'type': 'text', 'text':
              'Original audio follows. Each labelled window is independent; intervening gaps were not heard.'}]
    for start, end in select_windows(intervals):
        # Reuse the audited common-timeline decoder. Its one local video frame
        # is discarded; all model-visible images remain the native QA samples.
        media = reader.read(start, min(end, info['duration_sec']), fps=1, max_frames=1, audio=True)
        if not media.audio_samples or not media.audit['audio_content_available']:
            raise ValueError('No real audio content decoded for an audio QA window')
        raw = base64.b64decode(media.audio_wav, validate=True)
        window = {'start_sec': start, 'end_sec': min(end, info['duration_sec']),
                  'samples': media.audio_samples, 'sample_rate': 16000,
                  'wav_sha256': hashlib.sha256(raw).hexdigest(),
                  'source_timing': media.audit}
        parts.extend([
            {'type': 'text', 'text': f'Original audio [{start:.6f}, {window["end_sec"]:.6f}] seconds:'},
            {'type': 'input_audio', 'input_audio': {'data': media.audio_wav, 'format': 'wav'},
             'audio_window': window},
        ])
    if len(parts) == 1:
        raise ValueError('Audio QA produced no waveform inputs')
    return parts
