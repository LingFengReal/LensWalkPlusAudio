from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

from benchmarks.paper_benchmarks import normalize, normalize_subtitles, prepare, verify_prepared
from benchmarks.readers import JSONLReader
from utils.minicpm_qa import prepare_qa_messages


def image_url():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "blue").save(buffer, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def test_ego_zero_index_answer_and_no_rationale_leak(tmp_path):
    raw = {"q_uid": "q1", "question": "What happens?", "answer": "0",
           **{f"option{i}": str(i) for i in range(5)}, "rationale": "SECRET"}
    row, _ = next(normalize("egoschema", [raw], tmp_path))
    assert row["answer"] == "A"
    assert row["video_path"].endswith("q1.mp4")
    assert row["options"][0] == "A. 0"
    assert "SECRET" not in json.dumps(row)


def test_ego_separate_answers_selects_public_subset(tmp_path):
    raw = {"q_uid": "q1", "question": "Q", "options": ["a", "b"]}
    assert list(normalize("egoschema", [raw], tmp_path, answers={})) == []
    row, _ = next(normalize("egoschema", [raw], tmp_path, answers={"q1": 1}))
    assert row["answer"] == "B"


def test_mmvu_filters_open_ended_and_discards_expert_rationale(tmp_path):
    raw = {"id": "v1", "video": "https://huggingface.co/datasets/yale-nlp/MMVU/resolve/main/videos/Chemistry/0.mp4",
           "question_type": "multiple-choice", "question": "Q", "choices": {"A": "x", "B": "y"},
           "answer": "B", "metadata": {"rationale": "SECRET"}}
    rows = list(normalize("mmvu", [{**raw, "question_type": "open-ended"}, raw], tmp_path))
    assert len(rows) == 1
    assert rows[0][0]["video_path"].endswith("Chemistry/0.mp4")
    assert "SECRET" not in json.dumps(rows)


def test_video_mme_long_and_multiple_questions(tmp_path):
    raw = {"videoID": "youtube-id", "duration": "long", "questions": [
        {"question_id": "q1", "question": "Q", "options": ["A. x", "B. y"], "answer": "B"}]}
    rows = list(normalize("video-mme", [{**raw, "duration": "short"}, raw], tmp_path))
    assert len(rows) == 1
    assert rows[0][0]["options"] == ["A. x", "B. y"]


def test_lvbench_embedded_choices_no_time_reference_in_question(tmp_path):
    raw = {"key": "vid", "video_info": {"duration_minutes": 67}, "qa": [
        {"uid": 5, "question": "Q\n(A) x\n(B) y", "answer": "B", "time_reference": "ANSWER CLUE"}]}
    row, _ = next(normalize("lvbench", [raw], tmp_path))
    assert "options" not in row
    assert row["duration"] == 4020
    assert "ANSWER CLUE" not in json.dumps(row)


def test_longvideobench_long_filter_and_offset(tmp_path):
    raw = {"id": "q", "video_path": "clip.mp4", "duration": 900,
           "question": "Q", "candidates": ["x", "y"], "correct_choice": 1,
           "subtitle_path": "asr.json", "starting_timestamp_for_subtitles": 10}
    rows = list(normalize("longvideobench", [{**raw, "duration": 600}, raw], tmp_path))
    assert len(rows) == 1 and rows[0][0]["answer"] == "B"
    assert rows[0][1] == ("asr.json", 10)
    lines = normalize_subtitles([{"timestamp": [9.5, 11], "text": "hi"},
                                {"timestamp": [5000, None], "text": "outside"}], 10, 900)
    assert lines == [{"start": "00:00:00.000000", "end": "00:00:01.000000", "line": "hi"}]


def test_videommmu_ten_choices_images_and_native_path(tmp_path):
    raw = {"id": "adaptation_Physics_1", "question": "Q <image 1>",
           "options": [str(i) for i in range(10)], "answer": "J", "image 1": image_url()}
    row, _ = next(normalize("video-mmmu", [raw], tmp_path))
    assert row["answer"] == "J" and row["options"][-1] == "J. 9"
    assert row["video_path"].endswith("Science/adaptation_Physics_1.mp4")
    assert len(row["image_url"]) == 1
    with pytest.raises(ValueError, match="image"):
        list(normalize("video-mmmu", [{**raw, "image 1": None}], tmp_path))


def test_invalid_answer_not_guessed(tmp_path):
    row = {"q_uid": "q", "question": "Q", "options": ["a", "b"], "answer": 8}
    with pytest.raises(ValueError, match="outside"):
        list(normalize("egoschema", [row], tmp_path))


def test_missing_media_not_silently_excluded_and_no_partial_output(tmp_path):
    source = tmp_path/"data.json"
    source.write_text(json.dumps([{"q_uid": "q", "question": "Q", "options": ["a", "b"], "answer": 0}]))
    target = tmp_path/"prepared.jsonl"
    with pytest.raises(ValueError, match="invalid_samples"):
        prepare("egoschema", [source], tmp_path, target)
    assert not target.exists()


def test_normalized_reader_keeps_non_mp4_extension(tmp_path):
    source = tmp_path/"data.jsonl"
    source.write_text(json.dumps({"id": "q", "video_path": "clip.mkv", "question": "Q",
                                  "options": ["A. x", "B. y"], "answer": "B"})+"\n")
    item = next(iter(JSONLReader(str(source), video_root=str(tmp_path))))
    assert item["video_path"].endswith("clip.mkv")
    assert item["question"].count("A. x") == 1


def test_visual_qa_preserves_text_image_order_and_no_invented_pts():
    messages = [{"role": "system", "content": "observer instructions"},
                {"role": "user", "content": [{"type": "text", "text": "[3600-3620]"},
                    {"type": "image_url", "image_url": {"url": image_url()}},
                    {"type": "text", "text": "[7000-7010]"}]}]
    result, audit = prepare_qa_messages(messages)
    assert result[0]["content"][1] == "[3600-3620]"
    assert isinstance(result[0]["content"][2], Image.Image)
    assert result[0]["content"][3] == "[7000-7010]"
    assert audit["images"] == 1 and audit["audio_samples"] == 0
    with pytest.raises(ValueError, match="audio"):
        prepare_qa_messages([{"role": "user", "content": [{"type": "audio_url"}]}])


@pytest.mark.parametrize("dataset", ["video-mmmu", "longvideobench"])
def test_original_qa_loop_keeps_question_image_or_asr(tmp_path, monkeypatch, dataset):
    """Exercise the real QA loop with a fake Planner, without touching old runs."""
    import eval.infer_bench_summ_vcs as inference
    captured = []

    class ToolCall:
        id = "finish-1"
        function = SimpleNamespace(name="finish", arguments='{"answer":"A"}')

        def model_dump(self):
            return {"id": self.id, "type": "function", "function": {
                "name": self.function.name, "arguments": self.function.arguments}}

    class Message:
        content = None
        tool_calls = [ToolCall()]

        def model_dump(self):
            return {"role": "assistant", "content": self.content,
                    "tool_calls": [t.model_dump() for t in self.tool_calls]}

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            captured.append(json.loads(json.dumps(kwargs)))
            return SimpleNamespace(choices=[SimpleNamespace(message=Message())])

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(inference, "OpenAI", FakeClient)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://test.invalid/v1")
    monkeypatch.setenv("MLLM_BACKEND", "fake-observer")
    row = {"id": "q", "paper_dataset": dataset, "question": "Which choice?",
           "options": ["A. x", "B. y"], "answer": "A", "question_type": "multiple-choice",
           "duration": 2.0, "video_path": str(tmp_path/"unused.mp4")}
    if dataset == "video-mmmu":
        row["image_url"] = [image_url()]
    else:
        subtitles = tmp_path/"subtitles.json"
        subtitles.write_text(json.dumps([{"start": "00:00:00", "end": "00:00:01",
                                         "line": "TRANSCRIPT_EVIDENCE"}]))
        row["subtitle_path"] = str(subtitles)
    source = tmp_path/"qa.jsonl"
    source.write_text(json.dumps(row)+"\n")
    config = Path(__file__).resolve().parents[1]/"tool_configs/vcs_standard.yaml"
    argv = ["infer_bench_summ_vcs.py", "--bench_name", str(source), "--tool_config", str(config),
            "--model_name_or_path", "fake-planner", "--batch_size", "1", "--workers", "1",
            "--max_turns", "2"]
    if dataset == "longvideobench":
        argv += ["--use_subtitle", "True"]
    monkeypatch.setattr("sys.argv", argv)
    inference.main()
    user = captured[0]["messages"][1]["content"]
    if dataset == "video-mmmu":
        assert user[0]["image_url"]["url"] == image_url()
        assert user[0]["image_url"]["url"].count("data:image/") == 1
    else:
        assert "TRANSCRIPT_EVIDENCE" in user
    records = list((tmp_path/"results").glob("run_lods/**/all_conversations.jsonl"))
    assert len(records) == 1
    record = json.loads(records[0].read_text())
    assert record["score"] == 1 and record["sample_id"] == "q"
    assert record["paper_dataset"] == dataset and record["latency_seconds"] >= 0


def test_prepare_manifest_no_overwrite_and_duplicate_ids(tmp_path):
    row = {"q_uid": "q", "question": "Q", "options": ["a", "b"], "answer": 0, "duration": 180}
    (tmp_path/"q.mp4").write_bytes(b"media existence fixture")
    source = tmp_path/"source.json"
    source.write_text(json.dumps([row]))
    output = tmp_path/"qa.jsonl"
    manifest = prepare("egoschema", [source], tmp_path, output)
    assert manifest["questions"] == 1 and not manifest["matches_paper_question_count"]
    assert manifest["raw_audio"] is False
    assert verify_prepared(output)["questions"] == 1
    with pytest.raises(FileExistsError):
        prepare("egoschema", [source], tmp_path, output)
    source.write_text(json.dumps([row, row]))
    with pytest.raises(ValueError, match="Duplicate"):
        prepare("egoschema", [source], tmp_path, tmp_path/"duplicate.jsonl")
    output.write_text(output.read_text()+"\n")
    with pytest.raises(ValueError, match="QA changed"):
        verify_prepared(output)


def test_minicpm_chat_http_contract_and_existing_observe(tmp_path, monkeypatch):
    """Run both HTTP routes with a CPU fake model, including context rejection."""
    import contextlib
    import importlib.util
    import sys
    from types import ModuleType
    import numpy as np
    from fastapi.testclient import TestClient
    import transformers

    torch = ModuleType("torch")
    class FakeOOM(RuntimeError):
        pass
    torch.inference_mode = contextlib.nullcontext
    torch.cuda = SimpleNamespace(synchronize=lambda: None, reset_peak_memory_stats=lambda: None,
                                 max_memory_allocated=lambda: 0, empty_cache=lambda: None,
                                 OutOfMemoryError=FakeOOM)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(transformers, "AutoModel", object)
    path = Path(__file__).resolve().parents[2]/"MultiTest/deploy/minicpm45/server.py"
    spec = importlib.util.spec_from_file_location("minicpm_qa_http_test", path)
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)

    class Processor:
        length = 42
        tokenizer = SimpleNamespace(encode=lambda *a, **k: [1, 2])
        def __call__(self, *a, **k):
            return {"input_ids": np.zeros((1, self.length)), "pixel_values": [[]]}

    class Model:
        processor = Processor()
        def chat(self, **kwargs):
            kwargs["processor"]()
            return "blue frame"

    server.model = Model()
    client = TestClient(server.app)
    payload = {"model": "MiniCPM-o-4_5", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "[7000-7010] What appears?"},
        {"type": "image_url", "image_url": {"url": image_url()}}]}]}
    response = client.post("/v1/chat/completions", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "blue frame"
    assert body["usage"]["total_tokens"] == 44
    assert body["input_audit"]["images"] == 1 and body["input_audit"]["audio_samples"] == 0
    assert client.post("/v1/chat/completions", json={**payload, "stream": True}).status_code == 422
    old = client.post("/observe", json={"mode": "video", "prompt": "Describe", "start_sec": 0,
        "end_sec": 1, "frames": [{"pts_sec": 0, "image_url": image_url()}]})
    assert old.status_code == 200 and old.json()["input_audit"]["images"] == 1
    server.model.processor.length = 8193
    assert client.post("/v1/chat/completions", json=payload).status_code == 422
    assert isinstance(server.model.processor, Processor)
