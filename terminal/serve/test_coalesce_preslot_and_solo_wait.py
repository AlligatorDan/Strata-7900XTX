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


class CoalesceSoloWaitTest(unittest.TestCase):
    def test_solo_wait_wakes_early_when_sibling_arrives_and_routes_to_bgen(self):
        eng = _make_stub_engine(batch=4)
        sent = []
        eng._send = lambda line: sent.append(line)
        eng._coalesce = lambda c, p: sent.append("COALESCE_CALLED")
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


if __name__ == "__main__":
    unittest.main()
