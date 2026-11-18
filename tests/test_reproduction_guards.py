"""Regression tests for safeguards needed by reproducible benchmark runs."""
from __future__ import annotations

import unittest

from utils.tool_patch import ToolDispatcher
from vcs.vcs_dispatcher import CallContext, VCSDispatcher


class AnswerExtractionTest(unittest.TestCase):
    def test_accepts_unambiguous_answer_formats(self):
        cases = {
            "C": "C",
            "<answer>b</answer>": "B",
            r"\boxed{D}": "D",
            "Final answer: E": "E",
            "Option A": "A",
        }
        for text, expected in cases.items():
            self.assertEqual(ToolDispatcher.compute_score(text, expected), 1.0)

    def test_does_not_score_first_letter_mentioned_in_reasoning(self):
        # The previous extractor returned A here although the response never
        # committed to an answer.
        self.assertEqual(ToolDispatcher.compute_score("Option A is possible, but B needs more evidence.", "A"), 0.0)
        self.assertEqual(ToolDispatcher.compute_score("Option A is possible, but B needs more evidence.", "B"), 0.0)


class ScanNormalizationTest(unittest.TestCase):
    def setUp(self):
        self.dispatcher = VCSDispatcher()
        self.ctx = CallContext(
            video_path="mock.mp4", subtitles=None, duration_sec=180.0,
            prompt_time_range=None, clip_policy="intersect", min_span_sec=1e-6,
        )

    def test_missing_partition_strategy_defaults_to_ten_slices(self):
        got = self.dispatcher._normalize_scan(
            {"global_interval": {"start_sec": 0, "end_sec": 180}, "query": "find event"}, self.ctx
        )
        self.assertEqual(got["num_slices"], 10)
        self.assertNotIn("slice_duration_sec", got)

    def test_public_scan_name_reaches_normalizer(self):
        # Inference uses the config's public name, not partitioned_parallel.
        # A lightweight callable lets this test cover the dispatch branch
        # without invoking a visual model.
        self.dispatcher._registry["scan_observer"] = lambda args: args
        got = self.dispatcher.call_tool(
            {
                "name": "scan_observer",
                "arguments": {
                    "global_interval": {"start_sec": 0, "end_sec": 180},
                    "query": "find event",
                },
            },
            video_path="mock.mp4",
            duration_sec=180.0,
        )
        self.assertEqual(got["num_slices"], 10)
        self.assertNotIn("slice_duration_sec", got)

    def test_public_stitch_schema_accepts_flat_segments(self):
        self.dispatcher._registry["stitched_observer"] = lambda args: args
        got = self.dispatcher.call_tool(
            {
                "name": "stitched_observer",
                "arguments": {
                    "segments": [
                        {"start_sec": -1, "end_sec": 20, "fps": 1},
                        {"start_sec": 30, "end_sec": 60},
                    ],
                    "query": "compare the two moments",
                },
            },
            video_path="mock.mp4",
            duration_sec=180.0,
        )
        self.assertEqual(
            got["segments"],
            [
                {"interval": {"start_sec": 0.0, "end_sec": 20.0}, "fps": 1},
                {"interval": {"start_sec": 30.0, "end_sec": 60.0}},
            ],
        )

    def test_null_partition_strategy_defaults_to_ten_slices(self):
        got = self.dispatcher._normalize_scan(
            {
                "global_interval": {"start_sec": 0, "end_sec": 180},
                "num_slices": None,
                "slice_duration_sec": None,
                "query": "find event",
            }, self.ctx
        )
        self.assertEqual(got["num_slices"], 10)
        self.assertNotIn("slice_duration_sec", got)

    def test_conflicting_partition_strategies_prefer_slice_count(self):
        got = self.dispatcher._normalize_scan(
            {
                "global_interval": {"start_sec": 0, "end_sec": 180},
                "num_slices": 10,
                "slice_duration_sec": 30,
            },
            self.ctx,
        )
        self.assertEqual(got["num_slices"], 10)
        self.assertNotIn("slice_duration_sec", got)


if __name__ == "__main__":
    unittest.main()
