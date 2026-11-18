from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import threading
from types import SimpleNamespace
import wave

import numpy as np
import pytest

from avid.budget import BudgetExceeded, Ledger, Limits
from avid.clients import BackendError, Endpoint, ObserverClient
from avid.data import group_split, load_samples
from avid.media import AVReader, MediaError, probe
from avid.metrics import evaluate, match_events, normalize_gt, gt_timing_warnings
from avid.minicpm_input import AuditedProcessor, prepare_media
from avid.runner import fixed_windows, run_sample
from avid.runtime import EvidenceRuntime, Sampling
from avid.schema import parse_answer


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    root = tmp_path_factory.mktemp("avid_media")
    for name, freq, delay in [("normal.mp4", 440, 0), ("injected.mp4", 880, 0), ("delayed.mp4", 440, .35)]:
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=96x64:r=10:d=3.35"]
        if delay:
            cmd += ["-itsoffset", str(delay)]
        cmd += ["-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=48000:duration=3.0",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-y", str(root/name)]
        subprocess.run(cmd, check=True, capture_output=True)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(root/"normal.mp4"),
                    "-an", "-c:v", "copy", "-y", str(root/"silent_video.mov")], check=True)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(root/"delayed.mp4"),
                    "-c", "copy", "-output_ts_offset", "5", "-y", str(root/"offset.ts")], check=True)
    return root


def sample_for(media, tmp_path, positive=False):
    row = {"qa_id": "neg_source_0" if positive else "pos_source_0", "source_id": "source",
           "video_path": "normal.mp4", "duration": 3.4,
           "ground_truth": {"exists": "Yes" if positive else "No"}}
    if positive:
        row["ground_truth"].update(injection_type="BACKGROUND_SOUND", inconsistency_point="SECRET_GT_ONLY")
    path = tmp_path/"annotations.jsonl"
    path.write_text(json.dumps(row)+"\n")
    return next(load_samples(str(path), str(media)))


def event(start, end, category="BACKGROUND_SOUND"):
    return {"start_sec": start, "end_sec": end, "category": category,
            "visual_evidence": "blue screen", "audio_evidence": "tone", "explanation": "test"}


def waveform(group):
    with wave.open(io.BytesIO(base64.b64decode(group.audio_wav))) as handle:
        return np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")


def test_waveform_changes_while_visual_inputs_stay_identical(media):
    normal = AVReader(media/"normal.mp4").read(.2, 1.25, 2, 3, audio=True)
    changed = AVReader(media/"injected.mp4").read(.2, 1.25, 2, 3, audio=True)
    assert normal.frames == changed.frames
    assert not np.array_equal(waveform(normal), waveform(changed))
    assert normal.audio_samples == round(1.05*16000)
    assert all(.2 <= f["pts_sec"] < 1.25 for f in normal.frames)


def test_offsets_silence_and_tail_are_preserved(media):
    group = AVReader(media/"delayed.mp4").read(0, 1, 2, 3, audio=True)
    samples = waveform(group)
    assert np.max(np.abs(samples[:4500])) == 0
    assert np.mean(np.abs(samples[7000:])) > 100
    assert group.audit["audio_padding_seconds"] > .25
    reader = AVReader(media/"normal.mp4")
    tail = reader.read(2.75, 3.4, 2, 2, audio=True)
    assert tail.audio_samples == 10400
    assert tail.audit["audio_padding_seconds"] >= .39
    # A nonzero container origin must not remove the inter-stream offset.
    offset = AVReader(media/"offset.ts")
    delayed = offset.read(0, .8, 2, 2, audio=True)
    assert offset.info["origin_sec"] > 5
    assert delayed.audit["audio_padding_seconds"] > .2
    # A window shorter than a frame still displays the last frame and retains
    # all requested audio time, explicitly marked unavailable after stream end.
    tail = reader.read(3.35, 3.4, 2, 2, audio=True)
    assert tail.frames[0]["pts_sec"] == pytest.approx(3.3)
    assert tail.frames[0]["visible_start_sec"] == 3.35
    assert tail.audio_samples == 800
    assert tail.audit["audio_content_available"] is False
    _, audit = prepare_media(SimpleNamespace(**tail.payload(), mode="av", prompt="Describe"))
    assert audit["audio_samples"] == 800


def test_missing_audio_and_non_mp4(media, tmp_path):
    path = tmp_path/"data.json"
    path.write_text(json.dumps([{ "qa_id": "pos_source_0", "video_path": "silent_video.mov", "ground_truth": {"exists": "No"}}]))
    sample = next(load_samples(str(path), str(media)))
    assert sample.video_path.suffix == ".mov"
    reader = AVReader(sample.video_path)
    with pytest.raises(MediaError, match="audio stream"):
        reader.read(0, 1, 1, 1, audio=True)
    assert reader.read(0, 1, 1, 1, audio=False).audio_wav is None


def test_neutral_input_and_source_split(media, tmp_path):
    sample = sample_for(media, tmp_path, True)
    visible = json.dumps(sample.model_input(3.4))
    assert all(value not in visible for value in ["neg_", "injected", "SECRET_GT_ONLY", "source"])
    pair = replace(sample, sample_id="sample_another", qa_id="pos_source_0")
    split = group_split([sample, pair], 42, .5)
    assert len(set(split["assignments"].values())) == 1


def test_strict_event_schema():
    assert len(parse_answer({"has_conflict": True, "events": [event(0, 1), event(2, 3)]}, 3).prediction.events) == 2
    for value in [
        {"has_conflict": False, "events": [event(0, 1)]},
        {"has_conflict": True, "events": [event(2, 4)]},
        {"has_conflict": "false", "events": []},
        {"has_conflict": True, "events": [event(0, 1, "UNKNOWN")]},
    ]:
        with pytest.raises(ValueError):
            parse_answer(value, 3)
    assert parse_answer({"status": "insufficient_evidence", "prediction": None}, 3).prediction is None


def test_official_rounded_gt_keeps_original_endpoint_but_prediction_stays_strict():
    gt = {"exists": "Yes", "inconsistencies": [{"time_range": "from 270.6s to 288.2s",
          "injection_type": "BACKGROUND_SOUND"}]}
    conflict, events = normalize_gt(gt, 288.122, "fullvideo")
    assert conflict and events[0]["end_sec"] == 288.2
    with pytest.raises(ValueError):
        parse_answer({"has_conflict": True, "events": [event(270.6, 288.2)]}, 288.122)
    assert gt_timing_warnings(events, 288.122)[0]["within_rounding_tolerance"] is True


def test_official_gt_beyond_rounding_is_reported_without_altering_score_intervals():
    gt = {"exists": "Yes", "inconsistencies": [{"time_range": "from 377.0s to 392.1s",
          "injection_type": "BACKGROUND_SOUND"}]}
    _, events = normalize_gt(gt, 391.867, "fullvideo")
    assert events[0]["end_sec"] == 392.1
    warnings = gt_timing_warnings(events, 391.867)
    assert warnings[0]["excess_sec"] == pytest.approx(.233)
    assert warnings[0]["within_rounding_tolerance"] is False


class RecordingObserver:
    def __init__(self, fail=0):
        self.inputs = []
        self.fail = fail

    def observe(self, media, query):
        self.inputs.append(media)
        if len(self.inputs) <= self.fail:
            raise BackendError("temporary failure")
        return {"text": "test", "evidence": {"visual_evidence": "blue", "audio_evidence": "tone",
                "explanation": "test", "uncertainty": ""}, "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def test_scan_expansion_and_repeat_costs(media):
    reader = AVReader(media/"normal.mp4")
    client = RecordingObserver()
    ledger = Ledger(Limits(20, 8, 8))
    runtime = EvidenceRuntime(reader, client, ledger, Sampling(window_seconds=1, frames_per_window=2))
    runtime.call("scan_observer", {"global_interval": {"start_sec": 0, "end_sec": 3.4}, "num_slices": 2})
    assert len(client.inputs) == 4
    first = ledger.snapshot()
    runtime.call("segment_observer", {"interval": {"start_sec": 0, "end_sec": 1}})
    second = ledger.snapshot()
    assert second["audio_seconds"] == pytest.approx(first["audio_seconds"]+1)
    assert second["unique_audio_seconds"] == pytest.approx(3.4)
    assert second["sampled_frames_count"] > second["unique_frames_count"]
    assert second["reserved"] == [0, 0, 0]


def test_budget_rejected_before_any_request_and_retry_charged(media):
    reader = AVReader(media/"normal.mp4")
    client = RecordingObserver(fail=1)
    ledger = Ledger(Limits(8, 4, 4))
    runtime = EvidenceRuntime(reader, client, ledger, Sampling(retries=1))
    with pytest.raises(BudgetExceeded):
        runtime.call("segment_observer", {"interval": {"start_sec": 0, "end_sec": 3.4}})
    assert not client.inputs
    runtime.call("segment_observer", {"interval": {"start_sec": 0, "end_sec": 1}})
    assert ledger.snapshot()["audio_seconds"] == 2
    assert ledger.snapshot()["retries"] == 1
    assert ledger.snapshot()["observer_calls"] == 2


def test_atomic_reservations():
    ledger = Ledger(Limits(2, 2, 2))
    gate = threading.Barrier(2)
    reservations = []

    def acquire():
        gate.wait()
        try:
            reservations.append(ledger.reserve(2, 2, 2))
            return True
        except BudgetExceeded:
            return False

    with ThreadPoolExecutor(2) as pool:
        assert sum(pool.map(lambda _: acquire(), range(2))) == 1
    ledger.release(reservations[0])


def test_disjoint_segments_keep_separate_audio(media):
    observer = RecordingObserver()
    runtime = EvidenceRuntime(AVReader(media/"normal.mp4"), observer, Ledger(Limits()), Sampling())
    runtime.call("stitched_observer", {"segments": [{"interval": {"start_sec": 0, "end_sec": .5}},
                                                   {"interval": {"start_sec": 2, "end_sec": 2.5}}]})
    assert [(g.start_sec, g.end_sec) for g in observer.inputs] == [(0, .5), (2, 2.5)]
    assert runtime.ledger.snapshot()["audio_seconds"] == 1


def test_minicpm_prepared_input_and_context_audit(media):
    group = AVReader(media/"normal.mp4").read(.2, 1.25, 2, 3, audio=True)
    req = SimpleNamespace(**group.payload(), mode="av", prompt="Describe")
    content, audit = prepare_media(req)
    assert audit["audio_samples"] == group.audio_samples
    assert audit["images"] == len(group.frames)
    assert sum(x.size for x in content if isinstance(x, np.ndarray)) == group.audio_samples
    visual = replace(group, audio_wav=None, audio_samples=0)
    _, audit = prepare_media(SimpleNamespace(**visual.payload(), mode="video", prompt="Describe"))
    assert audit["images"] == len(group.frames) and audit["audio_samples"] == 0

    def processor(*args, **kwargs):
        assert kwargs["max_length"] is None
        return {"input_ids": np.zeros((1, 100)), "pixel_values": [[1, 2]]}

    audited = AuditedProcessor(processor, max_length=50)
    with pytest.raises(ValueError, match="input context"):
        audited("prompt", max_length=50)
    assert audited.audit["processor_input_tokens"] == 100


def test_matching_is_one_to_one_and_maximum_cardinality():
    gt = [event(0, 2), event(1, 3)]
    pred = [event(0, 3), event(0, 1)]
    assert len(match_events(pred, gt, .5)) == 2
    assert len(match_events([event(0, 2), event(0, 2)], [event(0, 2)], .5)) == 1


def test_failed_and_missing_samples_remain_in_metrics(media, tmp_path):
    normal = sample_for(media, tmp_path)
    abnormal = replace(normal, qa_id="neg_source_0", sample_id="sample_conflict",
                       ground_truth={"exists": "Yes", "inconsistencies": [{"time_range": "from 0s to 1s", "injection_type": "BACKGROUND_SOUND"}]})
    results = [{"sample_id": normal.sample_id, "status": "parse_error", "duration_sec": 3.4}]
    report = evaluate(results, [normal, abnormal], "fullvideo", official_dir=tmp_path/"official")
    assert report["accuracy"] == 0
    assert report["balanced_accuracy"] == 0
    assert report["failure_rate"] == 1
    assert report["events"]["fn"] == 1
    assert report["statuses"] == {"parse_error": 1, "missing": 1}


@pytest.fixture
def api_server():
    records = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            records.append((self.path, payload))
            if self.path.endswith("/observe"):
                _, audit = prepare_media(SimpleNamespace(**payload))
                body = {"text": json.dumps({"visual_evidence": "blue", "audio_evidence": "tone" if payload["mode"] == "av" else "unavailable",
                        "explanation": "mock evidence", "uncertainty": "synthetic"}), "input_audit": audit, "output_tokens": 10}
            elif self.path.startswith("/omni/"):
                body = {"choices": [{"message": {"role": "assistant", "content": json.dumps({"visual_evidence": "blue", "audio_evidence": "tone",
                        "explanation": "mock evidence", "uncertainty": "synthetic"})}, "finish_reason": "stop"}]}
            else:
                messages = payload["messages"]
                observed = any(m["role"] == "tool" for m in messages)
                basic = len(payload["tools"]) > 1
                diagnostic = "Before each observation" in messages[0]["content"]
                visual = "B0 visual control" in messages[0]["content"]
                if not observed and basic:
                    args = {"interval": {"start_sec": 0, "end_sec": 1.25}, "query": "Inspect evidence"}
                    if diagnostic:
                        args["diagnosis"] = {"hypotheses": [], "next_goal": "initial comparison", "stop_reason": ""}
                    name = "segment_observer"
                else:
                    answer = {"status": "insufficient_evidence", "prediction": None, "stop_reason": "no audio"} if visual else {
                        "status": "ok", "prediction": {"has_conflict": False, "events": []}, "stop_reason": "mock completed"}
                    name, args = "finish", {"answer": json.dumps(answer)}
                body = {"choices": [{"message": {"role": "assistant", "content": None,
                        "tool_calls": [{"id": "call_test", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
                        "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 100, "completion_tokens": 10}}
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", records
    server.shutdown()
    server.server_close()
    thread.join()


@pytest.mark.parametrize("mode", ["B0", "B1", "B2", "B3"])
def test_real_http_agent_loop_all_modes(media, tmp_path, api_server, mode):
    url, records = api_server
    sample = sample_for(media, tmp_path, True)
    config = {"planner": {"base_url": url+"/planner", "model": "test"},
              "observer": {"backend": "minicpm", "base_url": url, "model": "test"},
              "fixed_count": 2, "sampling": {"window_seconds": 1.25}, "max_turns": 4}
    result = run_sample(sample, mode, config)
    assert result["status"] == ("insufficient_evidence" if mode == "B0" else "ok"), result
    assert result["budget"]["reserved"] == [0, 0, 0]
    assert (result["budget"]["audio_seconds"] > 0) == (mode != "B0")
    if mode == "B3":
        assert result["diagnosis_history"][0]["next_goal"] == "initial comparison"
    visible = json.dumps(records)
    assert all(secret not in visible for secret in ["neg_source", "normal.mp4", "SECRET_GT_ONLY", str(media)])
    if mode == "B2":
        assert result["budget"]["planner_calls"] == 1


def test_b2_can_summarize_without_observer(media, tmp_path, api_server):
    url, records = api_server
    sample = sample_for(media, tmp_path)
    config = {"planner": {"base_url": url+"/planner", "model": "test"},
              "observer": {"backend": "minicpm", "base_url": url, "model": "test"}, "fixed_count": 2}
    saved = run_sample(sample, "B2", config, phase="observe")
    assert saved["phase"] == "observed"
    records.clear()
    config["observer"]["base_url"] = "http://127.0.0.1:1"
    result = run_sample(sample, "B2", config, phase="summarize", saved_observations=saved)
    assert result["status"] == "ok"
    assert result["budget"]["observer_calls"] == 0
    assert result["precomputed_budget"]["observer_calls"] == 1
    assert not any(path.endswith("observe") for path, _ in records)
    previous = {**result, "status": "model_error", "prediction": None}
    result["previous_attempts"] = [previous]
    report = evaluate([result], [sample], "segment")
    assert report["cost_totals"]["audio_seconds"] == pytest.approx(saved["budget"]["audio_seconds"])
    assert report["cost_totals"]["unique_audio_seconds"] == pytest.approx(3.4)
    assert report["cost_totals"]["planner_calls"] == 2


def test_omni_sends_exact_sampled_frames_and_waveform(media, api_server):
    url, records = api_server
    group = AVReader(media/"normal.mp4").read(1, 2.25, 2, 4, audio=True)
    client = ObserverClient("qwen_omni", Endpoint(url+"/omni", "test"))
    result = client.observe(group, "Inspect")
    assert result["server_input_confirmed"] is False
    payload = records[-1][1]
    content = payload["messages"][0]["content"]
    assert sum(item["type"] == "image_url" for item in content) == len(group.frames)
    assert sum(item["type"] == "audio_url" for item in content) == 1
    assert all(item["type"] != "video_url" for item in content)


def test_fixed_windows_do_not_depend_on_annotations():
    windows = fixed_windows(100, 8, 4)
    assert windows[0] == {"start_sec": 0, "end_sec": 8}
    assert windows[-1] == {"start_sec": 92, "end_sec": 100}


def test_cli_check_infer_resume_export_and_evaluate(media, tmp_path, api_server, monkeypatch):
    from avid.cli import main
    import yaml
    url, _ = api_server
    for prefix in ("OPENAI", "TOOL_OPENAI"):
        monkeypatch.delenv(prefix+"_BASE_URL", raising=False)
        monkeypatch.setenv(prefix+"_API_KEY", "TEST_SECRET_KEY")
    sample_for(media, tmp_path)
    annotations = str(tmp_path/"annotations.jsonl")
    common = ["--annotations", annotations, "--media-root", str(media)]
    assert main(["check", *common, "--task", "segment", "--output", str(tmp_path/"check.json")]) == 0
    assert main(["split", *common, "--output", str(tmp_path/"split.json")]) == 0
    config = {"planner": {"base_url": url+"/planner", "model": "test"},
              "observer": {"backend": "minicpm", "base_url": url, "model": "test"},
              "fixed_count": 2}
    cfg = tmp_path/"config.yaml"
    cfg.write_text(yaml.safe_dump(config))
    output = tmp_path/"run"
    args = ["infer", *common, "--mode", "B1", "--config", str(cfg), "--output-dir", str(output)]
    assert main(args) == 0
    assert main([*args, "--resume"]) == 0
    assert "TEST_SECRET_KEY" not in (output/"manifest.json").read_text()
    with pytest.raises(ValueError, match="existing sample result"):
        main(args)
    assert main(["evaluate", *common, "--task", "segment", "--predictions", str(output/"predictions.jsonl"),
                 "--output", str(tmp_path/"metrics.json"), "--official-dir", str(tmp_path/"official")]) == 0
    report = json.loads((tmp_path/"metrics.json").read_text())
    assert report["samples"] == 1 and report["accuracy"] == 1
    assert (tmp_path/"official/pos_source_0_result.json").exists()


def test_empty_final_and_invalid_observer_response_keep_raw_output(media, monkeypatch):
    from avid import clients
    group = AVReader(media/"normal.mp4").read(0, 1, 1, 1, audio=True)
    body = {"choices": [{"message": {"role": "assistant", "content": "not JSON"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 12}}
    monkeypatch.setattr(clients, "post_json", lambda *args: body)
    client = ObserverClient("qwen_omni", Endpoint("http://test", "test"))
    with pytest.raises(BackendError) as err:
        client.observe(group, "Check")
    assert err.value.response["text"] == "not JSON"
    assert err.value.response["usage"]["prompt_tokens"] == 11
    body["choices"][0]["message"]["content"] = ""
    with pytest.raises(BackendError) as err:
        client.observe(group, "Check")
    assert err.value.response["finish_reason"] == "length"
    runtime = EvidenceRuntime(AVReader(media/"normal.mp4"), client, Ledger(Limits()), Sampling())
    with pytest.raises(BackendError):
        runtime.call("segment_observer", {"interval": {"start_sec": 0, "end_sec": 1}})
    assert runtime.ledger.snapshot()["input_tokens"] == 11
    assert runtime.ledger.snapshot()["unconfirmed_submissions"] == 1


def test_total_frame_cap_applies_across_expanded_windows(media):
    client = RecordingObserver()
    runtime = EvidenceRuntime(AVReader(media/"normal.mp4"), client, Ledger(Limits()),
                              Sampling(fps=10, frames_per_window=8, window_seconds=1))
    runtime.call("segment_observer", {"interval": {"start_sec": 0, "end_sec": 3.4}, "max_total_frames": 5})
    assert sum(len(g.frames) for g in client.inputs) <= 5
    assert len(client.inputs) == 4


def test_short_audio_window_uses_charged_real_context(media):
    client = RecordingObserver()
    runtime = EvidenceRuntime(AVReader(media/"normal.mp4"), client, Ledger(Limits()), Sampling())
    runtime.call("segment_observer", {"interval": {"start_sec": 3.35, "end_sec": 3.4}})
    supplied = client.inputs[0]
    assert supplied.start_sec == pytest.approx(3.28)
    assert supplied.end_sec == pytest.approx(3.4)
    assert supplied.audio_samples == 1920
    assert runtime.ledger.snapshot()["audio_seconds"] == pytest.approx(.12)
    assert runtime.trace[0]["requested_tool_args"]["interval"]["start_sec"] == 3.35


def test_corrupt_missing_media_is_scored_without_dropping_sample(media, tmp_path):
    sample = sample_for(media, tmp_path, True)
    sample = replace(sample, video_path=tmp_path/"missing.mp4", declared_duration=None)
    report = evaluate([], [sample], "segment", official_dir=tmp_path/"official")
    assert report["samples"] == 1 and report["failure_rate"] == 1
    assert report["events"]["fn"] == 1
    assert report["per_sample"][0]["duration_unavailable"] is True


def test_official_fullvideo_export_preserves_conditional_denominator(media, tmp_path):
    sample = sample_for(media, tmp_path)
    sample = replace(sample, qa_id="neg_source_0", ground_truth={"exists": "Yes", "inconsistencies": [
        {"time_range": "from 0s to 1s", "injection_type": "BACKGROUND_SOUND"},
        {"time_range": "from 2s to 3s", "injection_type": "BACKGROUND_SOUND"}]})
    row = {"sample_id": sample.sample_id, "status": "ok", "duration_sec": 3.4,
           "prediction": {"has_conflict": True, "events": [event(0, 1), event(2, 3), event(3, 3.4)]}}
    report = evaluate([row], [sample], "fullvideo", official_dir=tmp_path/"official")
    assert report["events"]["tp"] == 2 and report["events"]["fp"] == 1
    assert report["official_structural"]["conditional_gt_miou"] == 1
    assert report["official_structural"]["reference_accuracy_at_iou"]["0.5"] == pytest.approx(2/3)
    exported = json.loads((tmp_path/"official/neg_source_0_result.json").read_text())
    assert len(exported["pred_metrics"]) == 2
    assert len(exported["parsed_answer"]["inconsistencies"]) == 3
    assert all(m["iou"] == 1 for m in exported["pred_metrics"])


def test_resume_preserves_failed_attempt_costs(media, tmp_path, monkeypatch):
    from avid import cli
    import yaml
    sample = sample_for(media, tmp_path)
    for prefix in ("OPENAI", "TOOL_OPENAI"):
        monkeypatch.delenv(prefix+"_BASE_URL", raising=False)
    cfg = tmp_path/"config.yaml"
    cfg.write_text(yaml.safe_dump({"planner": {"base_url": "http://test", "model": "test"},
        "observer": {"backend": "minicpm", "base_url": "http://test", "model": "test"}}))
    attempts = iter([
        {"sample_id": sample.sample_id, "status": "model_error", "budget": {"audio_seconds": 1}},
        {"sample_id": sample.sample_id, "status": "ok", "duration_sec": 3.4,
         "prediction": {"has_conflict": False, "events": []}, "budget": {"audio_seconds": 2}},
    ])
    monkeypatch.setattr(cli, "run_sample", lambda *args, **kwargs: next(attempts))
    output = tmp_path/"run"
    args = ["infer", "--annotations", str(tmp_path/"annotations.jsonl"), "--media-root", str(media),
            "--mode", "B1", "--config", str(cfg), "--output-dir", str(output)]
    assert cli.main(args) == 1
    assert cli.main([*args, "--resume"]) == 0
    row = json.loads((output/"predictions.jsonl").read_text())
    assert row["previous_attempts"][0]["status"] == "model_error"
    report = evaluate([row], [sample], "segment")
    assert report["cost_totals"]["audio_seconds"] == 3
    assert report["attempt_statuses"] == {"model_error": 1, "ok": 1}
