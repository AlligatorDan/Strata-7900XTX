"""Regression tests for BCO preslot release on _take_control exceptions and opt-in COALESCE_SOLO_WAIT_MS."""
import threading
import time
import unittest
from unittest import mock

from serve import server


def _make_stub_engine(batch=4):
    eng = server.StrataEngine.__new__(server.StrataEngine)
    eng.gen = 1
    eng.batch = batch
    eng.slot_cv = threading.Condition()
    eng.ctl = threading.Lock()
    eng.ctl_epoch = 0
    eng.waiting = 0
    eng.wait_lens = []
    eng.arrivals = []
    eng.slot_busy = [False] * batch
    eng.slot_order = list(range(batch))
    eng.slot_group = [0] * batch
    eng.slot_groups = 1
    eng.slot_claims = set()
    eng.slot_releasing = set()
    eng.slot_held = [[] for _ in range(batch)]
    eng.slot_prompt = [[] for _ in range(batch)]
    eng.slot_used = [0.0] * batch
    eng.slot_live = [None] * batch
    eng.lines = None
    eng.slot_q = [None] * batch
    eng.info = {}
    eng.last = {}
    eng.alive = lambda: True
    eng.sampling_keys = lambda *a, **kw: ""
    eng.pen_from_key = lambda *a, **kw: ""
    eng._turn_in_slot = lambda p: False
    eng._send_for = lambda *a, **kw: None
    eng._drain_control = lambda *a, **kw: None
    eng._quarantine_control = lambda *a, **kw: None
    eng._orphan_seen = {}
    return eng


class PreslotReleaseTest(unittest.TestCase):
    def _run_raises(self, exc):
        eng = _make_stub_engine(batch=2)
        cancel = threading.Event()
        # Simulate _coalesce having reserved slot 1 for this waiting request
        eng.slot_busy[1] = True
        eng.slot_claims.add(1)
        cancel._strata_preslot = 1

        def fake_take_control(*args, **kwargs):
            if False:
                yield None
            raise exc

        eng._take_control = fake_take_control
        gen = eng.generate_batched([1, 2, 3, 4], 8, {}, cancel)
        with self.assertRaises(type(exc)):
            next(gen)
        self.assertFalse(eng.slot_busy[1])
        self.assertNotIn(1, eng.slot_claims)
        self.assertIsNone(getattr(cancel, "_strata_preslot", None))

    def test_preslot_released_on_queue_wait_expired(self):
        self._run_raises(server.QueueWaitExpired("expired"))

    def test_preslot_released_on_engine_died(self):
        self._run_raises(server.EngineDied("died"))

    def test_preslot_released_on_generator_close(self):
        eng = _make_stub_engine(batch=2)
        cancel = threading.Event()
        eng.slot_busy[1] = True
        eng.slot_claims.add(1)
        cancel._strata_preslot = 1

        def fake_take_control(*args, **kwargs):
            yield None  # heartbeat while waiting
            return True

        eng._take_control = fake_take_control
        gen = eng.generate_batched([1, 2, 3, 4], 8, {}, cancel)
        self.assertIsNone(next(gen))
        gen.close()  # raises GeneratorExit inside yield from self._take_control
        self.assertFalse(eng.slot_busy[1])
        self.assertNotIn(1, eng.slot_claims)
        self.assertIsNone(getattr(cancel, "_strata_preslot", None))

    def test_preslot_release_ignores_stale_generation_after_restart(self):
        eng = _make_stub_engine(batch=2)
        eng.gen = 2  # engine restarted; new generation owns slot 1
        eng.slot_busy[1] = True
        eng.slot_claims.add(1)
        cancel = threading.Event()
        cancel._strata_preslot = 1
        cancel._strata_preslot_gen = 1  # from the old generation before restart

        eng._release_preslot(cancel)

        self.assertTrue(eng.slot_busy[1])
        self.assertIn(1, eng.slot_claims)
        self.assertIsNone(getattr(cancel, "_strata_preslot", None))
        self.assertIsNone(getattr(cancel, "_strata_preslot_gen", None))

    def test_stale_preslot_not_consumed_after_restart(self):
        import queue
        eng = _make_stub_engine(batch=2)
        eng.gen = 2  # engine restarted
        eng.slot_busy = [False, True]  # slot 1 is now owned by another request on gen 2
        eng.lines = queue.Queue()
        eng.slot_q = [queue.Queue() for _ in range(2)]
        sent = []
        eng._send = lambda line: sent.append(line)
        eng.pick_slot = lambda p, patience_until=None: 0

        def stop_at_control(*args, **kwargs):
            raise RuntimeError("STOP_TEST_AFTER_SEND")
            yield None

        eng._control = stop_at_control
        cancel = threading.Event()
        cancel._strata_preslot = 1
        cancel._strata_preslot_gen = 1  # stale preslot from gen 1

        gen = eng.generate_batched([1, 2, 3, 4], 8, {}, cancel)
        with self.assertRaisesRegex(RuntimeError, "STOP_TEST_AFTER_SEND"):
            next(gen)

        self.assertIsNone(getattr(cancel, "_strata_preslot", None))
        self.assertIsNone(getattr(cancel, "_strata_preslot_gen", None))
        self.assertTrue(any(s.startswith("BGEN 0 ") for s in sent), sent)
        self.assertFalse(any(s.startswith("BGEN 1 ") for s in sent), sent)
        self.assertTrue(eng.slot_busy[1])

    def test_coalesce_rolls_back_preslots_when_bco_send_fails(self):
        eng = _make_stub_engine(batch=4)
        eng.slot_busy = [True, False, False, False]
        sent = []

        def fail_second_bco(line):
            sent.append(line)
            if len(sent) == 2:
                raise server.EngineDied("died mid-bco")

        eng._send = fail_second_bco
        lead_cancel = threading.Event()
        f1_cancel = threading.Event()
        f2_cancel = threading.Event()
        p_lead = list(range(1, 65))
        p_f1 = list(range(101, 165))
        p_f2 = list(range(201, 265))
        eng.wait_lens = [
            [len(p_f1), time.monotonic(), True, p_f1, f1_cancel],
            [len(p_f2), time.monotonic(), True, p_f2, f2_cancel],
        ]

        with mock.patch.object(server, "COALESCE_PREFILL", 4), \
                mock.patch.object(server, "COALESCE_TOKENS", 16384), \
                mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
                mock.patch.object(server, "COALESCE_WAIT_MS", 0):
            with self.assertRaises(server.EngineDied):
                eng._coalesce(lead_cancel, p_lead, lead_slot=0)

        self.assertEqual(len(sent), 2)
        self.assertEqual(eng.slot_busy, [True, False, False, False])
        self.assertEqual(eng.slot_claims, set())
        for fc in (f1_cancel, f2_cancel):
            self.assertIsNone(getattr(fc, "_strata_preslot", None))
            self.assertIsNone(getattr(fc, "_strata_preslot_gen", None))
            self.assertFalse(getattr(fc, "_strata_co", False))


class CoalesceSoloWaitTest(unittest.TestCase):
    def test_solo_wait_wakes_early_when_sibling_arrives_and_routes_to_bgen(self):
        eng = _make_stub_engine(batch=4)
        sent = []
        eng._send = lambda line: sent.append(line)
        eng._coalesce = lambda c, p, lead_slot=None: sent.append("COALESCE_CALLED")
        eng.pick_slot = lambda p, patience_until=None: 0

        # Minimal queue stubs for BGEN path
        import queue
        eng.lines = queue.Queue()
        eng.slot_q = [queue.Queue() for _ in range(4)]

        def stop_at_control(*args, **kwargs):
            raise RuntimeError("STOP_TEST_AFTER_SEND")
            yield None

        eng._control = stop_at_control
        cancel = threading.Event()
        prompt = list(range(600))

        def sibling_arrive():
            time.sleep(0.03)
            with eng.slot_cv:
                eng.waiting += 1
                eng.slot_cv.notify_all()

        t = threading.Thread(target=sibling_arrive)
        t.start()
        t0 = time.monotonic()
        with mock.patch.object(server, "COALESCE_PREFILL", 4), \
                mock.patch.object(server, "COALESCE_SOLO_WAIT_MS", 500):
            gen = eng.generate_batched(prompt, 8, {}, cancel)
            with self.assertRaisesRegex(RuntimeError, "STOP_TEST_AFTER_SEND"):
                next(gen)
        dt = time.monotonic() - t0
        t.join(timeout=2)

        # Woke up far before the 500 ms ceiling and went straight to BGEN + _coalesce (never solo GEN)
        self.assertLess(dt, 0.35)
        self.assertIn("COALESCE_CALLED", sent)
        self.assertTrue(any(s.startswith("BGEN 0 ") for s in sent), sent)
        self.assertFalse(any(s.startswith("GEN ") for s in sent), sent)

    def test_solo_wait_default_zero_keeps_immediate_solo(self):
        eng = _make_stub_engine(batch=4)
        sent = []
        eng._send = lambda line: sent.append(line)

        def stop_at_control(*args, **kwargs):
            raise RuntimeError("STOP_TEST_AFTER_SEND")
            yield None

        eng._control = stop_at_control
        cancel = threading.Event()
        prompt = list(range(600))

        with mock.patch.object(server, "COALESCE_PREFILL", 4), \
                mock.patch.object(server, "COALESCE_SOLO_WAIT_MS", 0):
            gen = eng.generate_batched(prompt, 8, {}, cancel)
            with self.assertRaisesRegex(RuntimeError, "STOP_TEST_AFTER_SEND"):
                next(gen)
        self.assertTrue(any(s.startswith("GEN ") for s in sent), sent)


class CoalesceDeltaBudgetTest(unittest.TestCase):
    def test_delta_budget_allows_long_warm_prompts_with_small_unread_delta(self):
        eng = _make_stub_engine(batch=4)
        sent = []
        eng._send = lambda line: sent.append(line)
        eng.slot_busy = [True, False, False, False]
        # Lead in slot 0 has 70000 held tokens + 1000 unread; follower wants slot 1 with 70000 held + 1000 unread.
        lead_prefix = list(range(1, 70001))
        foll_prefix = list(range(100001, 170001))
        eng.slot_held[0] = lead_prefix
        eng.slot_held[1] = foll_prefix
        lead_prompt = lead_prefix + list(range(500001, 501001))
        foll_prompt = foll_prefix + list(range(600001, 601001))

        lead_cancel = threading.Event()
        foll_cancel = threading.Event()
        eng.wait_lens = [[len(foll_prompt), time.monotonic(), True, foll_prompt, foll_cancel]]

        # With default full-prompt budgeting (COALESCE_TOKENS=96000), 71K + 71K = 142K > 96K -> rejected
        with mock.patch.object(server, "COALESCE_PREFILL", 4), \
                mock.patch.object(server, "COALESCE_TOKENS", 96000), \
                mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
                mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                mock.patch.object(server, "COALESCE_DELTA_BUDGET", False):
            eng._coalesce(lead_cancel, lead_prompt, lead_slot=0)
        self.assertEqual(sent, [])
        self.assertIsNone(getattr(foll_cancel, "_strata_preslot", None))

        # With COALESCE_DELTA_BUDGET=True, unread 1000 + 1000 = 2000 <= 96000 -> coalesced into slot 1!
        with mock.patch.object(server, "COALESCE_PREFILL", 4), \
                mock.patch.object(server, "COALESCE_TOKENS", 96000), \
                mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
                mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                mock.patch.object(server, "COALESCE_DELTA_BUDGET", True):
            eng._coalesce(lead_cancel, lead_prompt, lead_slot=0)
        self.assertEqual(len(sent), 1)
        self.assertTrue(sent[0].startswith("BCO 1 "), sent[0][:40])
        self.assertEqual(getattr(foll_cancel, "_strata_preslot", None), 1)

    def test_max_skew_blocks_tiny_warm_paired_with_giant_prefill(self):
        # 1) Tiny warm lead (100 unread) + giant cold follower (8000 unread) -> blocked when COALESCE_MAX_SKEW=4096
        eng = _make_stub_engine(batch=4)
        sent = []
        eng._send = lambda line: sent.append(line)
        eng.slot_busy = [True, False, False, False]
        lead_prefix = list(range(1, 5001))
        eng.slot_held[0] = lead_prefix
        lead_prompt = lead_prefix + list(range(50001, 50101))  # 100 unread
        giant_prompt = list(range(80001, 88001))               # 8000 unread
        foll_cancel = threading.Event()
        eng.wait_lens = [[len(giant_prompt), time.monotonic(), True, giant_prompt, foll_cancel]]
        with mock.patch.object(server, "COALESCE_PREFILL", 4), \
                mock.patch.object(server, "COALESCE_TOKENS", 96000), \
                mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
                mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                mock.patch.object(server, "COALESCE_DELTA_BUDGET", True), \
                mock.patch.object(server, "COALESCE_MAX_SKEW", 4096):
            eng._coalesce(threading.Event(), lead_prompt, lead_slot=0)
        self.assertEqual(sent, [])
        self.assertIsNone(getattr(foll_cancel, "_strata_preslot", None))

        # 2) Giant cold lead (8000 unread) + tiny warm follower (100 unread) -> also blocked
        eng = _make_stub_engine(batch=4)
        sent = []
        eng._send = lambda line: sent.append(line)
        eng.slot_busy = [True, False, False, False]
        foll_prefix = list(range(1, 5001))
        eng.slot_held[1] = foll_prefix
        warm_foll = foll_prefix + list(range(50001, 50101))    # 100 unread
        foll_cancel = threading.Event()
        eng.wait_lens = [[len(warm_foll), time.monotonic(), True, warm_foll, foll_cancel]]
        with mock.patch.object(server, "COALESCE_PREFILL", 4), \
                mock.patch.object(server, "COALESCE_TOKENS", 96000), \
                mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
                mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                mock.patch.object(server, "COALESCE_DELTA_BUDGET", True), \
                mock.patch.object(server, "COALESCE_MAX_SKEW", 4096):
            eng._coalesce(threading.Event(), giant_prompt, lead_slot=0)
        self.assertEqual(sent, [])
        self.assertIsNone(getattr(foll_cancel, "_strata_preslot", None))

        # 3) Cold burst (8000 + 8000) and warm burst (100 + 600) are BOTH still coalesced
        for p1, p2 in [
            (list(range(1, 8001)), list(range(20001, 28001))),
            (list(range(1, 101)), list(range(20001, 20601))),
        ]:
            eng = _make_stub_engine(batch=4)
            sent = []
            eng._send = lambda line: sent.append(line)
            eng.slot_busy = [True, False, False, False]
            fc = threading.Event()
            eng.wait_lens = [[len(p2), time.monotonic(), True, p2, fc]]
            with mock.patch.object(server, "COALESCE_PREFILL", 4), \
                    mock.patch.object(server, "COALESCE_TOKENS", 96000), \
                    mock.patch.object(server, "COALESCE_MIN_REQS", 2), \
                    mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                    mock.patch.object(server, "COALESCE_DELTA_BUDGET", True), \
                    mock.patch.object(server, "COALESCE_MAX_SKEW", 4096):
                eng._coalesce(threading.Event(), p1, lead_slot=0)
            self.assertEqual(len(sent), 1)
            self.assertEqual(getattr(fc, "_strata_preslot", None), 1)

    def test_apply_cfg_server_env_and_phase_transition(self):
        import os
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_COALESCE_MAX_SKEW", None)
            old_val = server.COALESCE_MAX_SKEW
            try:
                server.apply_cfg_server_env({"STRATA_COALESCE_MAX_SKEW": "4096"})
                self.assertEqual(server.COALESCE_MAX_SKEW, 4096)
            finally:
                server.COALESCE_MAX_SKEW = old_val

        # Service._note transitions phase from "reading the prompt" -> "generating" even when evs is empty
        svc = server.Service.__new__(server.Service)
        svc.status_lock = threading.Lock()
        svc.status = {"state": "generating", "phase": "reading the prompt", "generated": 0, "first_token": None}
        svc.rate = server.collections.deque()
        svc._note(1, [])
        self.assertEqual(svc.status["phase"], "generating")
        self.assertEqual(svc.status["generated"], 1)
        self.assertIsNotNone(svc.status["first_token"])


if __name__ == "__main__":
    unittest.main()
