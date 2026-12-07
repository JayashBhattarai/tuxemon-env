"""Replay small golden traces produced by the independently loaded engine.

These run without the reference environment. Regenerate the fixture only by
running compare_official_engine.py against the pinned checkout, not locally.
"""

import hashlib
import json
from pathlib import Path
import unittest

from .golden import LocalBattle, differences, replay


class ReferenceReplayTests(unittest.TestCase):
    def test_recorded_official_entry_knockout_boundaries(self):
        path = Path(__file__).parent / "fixtures/official_entry_ko_regressions.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["revision"], "9e6258ff726b786040a267e8bdbbf037b560285e")
        self.assertEqual(report["failed"], 0)
        self.assertEqual(len(report["cases"]), 2)
        for case in report["cases"]:
            with self.subTest(case=case["name"]):
                expected = case["official_trace"]
                digest = hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
                self.assertEqual(digest, case["trace_sha256"])
                actual, _ = replay(case, LocalBattle, case["choices"])
                self.assertEqual(differences(actual, expected), [])

    def test_recorded_official_item_traces_at_both_levels(self):
        path = Path(__file__).parent / "fixtures/official_item_regressions.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["revision"], "9e6258ff726b786040a267e8bdbbf037b560285e")
        self.assertEqual(report["failed"], 0)
        self.assertEqual(len(report["cases"]), 12)
        self.assertEqual({c["fixture"]["level"] for c in report["cases"]}, {50, 100})
        for case in report["cases"]:
            with self.subTest(case=case["name"]):
                expected = case["official_trace"]
                digest = hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
                self.assertEqual(digest, case["trace_sha256"])
                actual, _ = replay(case, LocalBattle, case["choices"])
                self.assertEqual(differences(actual, expected), [])

    def test_recorded_official_traces(self):
        path = Path(__file__).parent / "fixtures/official_regressions.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["revision"], "9e6258ff726b786040a267e8bdbbf037b560285e")
        self.assertEqual(report["failed"], 0)
        self.assertEqual(len(report["cases"]), 2)
        for case in report["cases"]:
            with self.subTest(case=case["name"]):
                expected = case["official_trace"]
                digest = hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
                self.assertEqual(digest, case["trace_sha256"])
                actual, _ = replay(case, LocalBattle, case["choices"])
                self.assertEqual(differences(actual, expected), [])
