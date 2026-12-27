"""serve/test_admit_prefix_first.py - STRATA_ADMIT_PREFIX_FIRST=1 prefix-affinity aged admission tests (no GPU)."""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server as srv  # noqa: E402


class _FakeEngine:
    SLOT_PREFIX_MIN = srv.StrataEngine.SLOT_PREFIX_MIN
    _admit_next = srv.StrataEngine._admit_next

    def __init__(self, batch: int = 2):
        self.batch = batch
        self.slot_busy = [False] * batch
        self.slot_held = [[] for _ in range(batch)]
        self.wait_lens = []
        self._slot_waiters = {}

    def _slot_prefix(self, b: int, prompt: list[int], agreed: dict) -> int:
        held = self.slot_held[b]
        n = min(len(held), len(prompt))
        m = 0
        while m < n and held[m] == prompt[m]:
            m += 1
        return m


class AdmitPrefixFirstTests(unittest.TestCase):
    def test_prefix_waiter_beats_short_newcomer(self):
        eng = _FakeEngine(batch=2)
        shared = list(range(1, 900))
        eng.slot_held[0] = shared
        now = time.monotonic()
        c_short, c_pfx = threading.Event(), threading.Event()
        e_short = [200, now - 1.0, True, list(range(9000, 9200)), c_short, False]
        e_pfx = [1200, now - 0.5, True, shared + list(range(2000, 2300)), c_pfx, False]
        eng.wait_lens = [e_short, e_pfx]
        with mock.patch.object(srv, "ADMIT_PREFIX_FIRST", True), \
             mock.patch.object(srv, "ADMIT_SHORT_FIRST", 512), \
             mock.patch.object(srv, "ADMIT_MAX_WAIT_S", 30.0):
            self.assertIs(eng._admit_next(), e_pfx)

    def test_aged_waiter_beats_prefix_for_starvation_freedom(self):
        eng = _FakeEngine(batch=2)
        shared = list(range(1, 900))
        eng.slot_held[0] = shared
        now = time.monotonic()
        c_old, c_pfx = threading.Event(), threading.Event()
        e_old = [2000, now - 45.0, True, list(range(5000, 7000)), c_old, False]
        e_pfx = [1200, now - 0.2, True, shared + list(range(2000, 2300)), c_pfx, False]
        eng.wait_lens = [e_old, e_pfx]
        with mock.patch.object(srv, "ADMIT_PREFIX_FIRST", True), \
             mock.patch.object(srv, "ADMIT_MAX_WAIT_S", 30.0):
            self.assertIs(eng._admit_next(), e_old)

    def test_two_aged_waiters_use_pure_fifo(self):
        eng = _FakeEngine(batch=2)
        shared = list(range(1, 900))
        eng.slot_held[0] = shared
        now = time.monotonic()
        c_older_cold, c_newer_pfx = threading.Event(), threading.Event()
        e_older = [2000, now - 45.0, True, list(range(5000, 7000)), c_older_cold, False]
        e_newer = [1200, now - 35.0, True, shared + list(range(2000, 2300)), c_newer_pfx, False]
        eng.wait_lens = [e_newer, e_older]
        with mock.patch.object(srv, "ADMIT_PREFIX_FIRST", True), \
             mock.patch.object(srv, "ADMIT_MAX_WAIT_S", 30.0):
            self.assertIs(eng._admit_next(), e_older)

    def test_preslot_follower_wins_even_without_slot_waiters(self):
        eng = _FakeEngine(batch=2)
        shared = list(range(1, 900))
        eng.slot_held[0] = shared
        now = time.monotonic()
        c_pfx, c_bco = threading.Event(), threading.Event()
        c_bco._strata_preslot = 1
        e_pfx = [1200, now - 1.0, True, shared + list(range(2000, 2300)), c_pfx, False]
        e_bco = [2000, now - 0.1, True, list(range(8000, 10000)), c_bco, False]
        eng.wait_lens = [e_pfx, e_bco]
        with mock.patch.object(srv, "ADMIT_PREFIX_FIRST", True), \
             mock.patch.object(srv, "ADMIT_MAX_WAIT_S", 30.0):
            self.assertIs(eng._admit_next(), e_bco)

    def test_can_coalesce_engine_handles_unset_info_and_bco_flag(self):
        eng = object.__new__(srv.StrataEngine)
        eng.muse_engine = True
        self.assertFalse(eng._can_coalesce_engine())
        eng.info = {"bco": 0}
        self.assertFalse(eng._can_coalesce_engine())
        eng.info = {"bco": 1}
        self.assertTrue(eng._can_coalesce_engine())

    def test_off_preserves_fifo_and_short_first(self):
        eng = _FakeEngine(batch=2)
        shared = list(range(1, 900))
        eng.slot_held[0] = shared
        now = time.monotonic()
        c1, c2 = threading.Event(), threading.Event()
        e_cold = [2000, now - 5.0, True, list(range(5000, 7000)), c1, False]
        e_pfx = [2000, now - 1.0, True, shared + list(range(2000, 3100)), c2, False]
        eng.wait_lens = [e_cold, e_pfx]
        with mock.patch.object(srv, "ADMIT_PREFIX_FIRST", False), \
             mock.patch.object(srv, "ADMIT_SHORT_FIRST", 0), \
             mock.patch.object(srv, "ADMIT_MAX_WAIT_S", 30.0):
            self.assertIs(eng._admit_next(), e_cold)
        # With ADMIT_SHORT_FIRST=512 and ADMIT_PREFIX_FIRST=False, short beats long even if long matches prefix.
        e_short = [300, now - 0.5, True, list(range(9000, 9300)), threading.Event(), False]
        eng.wait_lens = [e_pfx, e_short]
        with mock.patch.object(srv, "ADMIT_PREFIX_FIRST", False), \
             mock.patch.object(srv, "ADMIT_SHORT_FIRST", 512), \
             mock.patch.object(srv, "ADMIT_MAX_WAIT_S", 30.0):
            self.assertIs(eng._admit_next(), e_short)


if __name__ == "__main__":
    unittest.main()
