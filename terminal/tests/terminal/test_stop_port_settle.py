"""Host._stop_child port settle check (upstream 43e971d62 R3 + 96696a03a):
a server that ends with a non-zero code but lets go of its port within STOP_SETTLE is stopped, not failed,
and Windows uses a 3 s connect timeout so closed loopback ports are seen as free."""
from __future__ import annotations

import socket
import threading
import unittest
from unittest import mock

from strata_control import runtime


class StopPortSettle(unittest.TestCase):
    class Child:
        pid = 4242
        returncode = None

        def __init__(self, code):
            self.code = code

        def poll(self):
            return None if self.returncode is None else self.returncode

        def send_signal(self, *a):
            pass

        def wait(self, timeout=None):
            self.returncode = self.code
            return self.code

    def host(self, code, port):
        host = runtime.Host.__new__(runtime.Host)
        host.child = self.Child(code)
        host.ready_path = None
        host.owner_write_fd = None
        host.owner_write = None
        host.shutdown_timeout = 1.0
        host.args = ["--host", "127.0.0.1", "--port", str(port)]
        host.last_teardown_s = None
        return host

    def test_exit_code_one_with_the_port_going_free_is_a_stop(self):
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.listen(64)                                          # a roomy backlog: Windows answers a connect to a full one with a refusal after 2 s, as it does to a closed port
        threading.Timer(1.0, probe.close).start()                 # the engine under the server lets go of its port a second later
        out = self.host(1, port)._stop_child()
        self.assertTrue(out["ok"], out)
        self.assertEqual((out["state"], out["exit_code"], out["server_exit_code"]), ("stopped", 0, 1))
        self.assertNotIn("error", out)

    def test_exit_code_one_with_the_port_still_held_is_still_a_failed_stop(self):
        held = socket.socket()
        held.bind(("127.0.0.1", 0))
        held.listen(64)                                           # (never accepted, but the kernel completes the connects: something holds the port)
        self.addCleanup(held.close)
        with mock.patch.object(runtime, "STOP_SETTLE", 0.5):
            out = self.host(1, held.getsockname()[1])._stop_child()
        self.assertFalse(out["ok"])
        self.assertEqual((out["state"], out["error"], out["exit_code"]), ("failed", "server_stop_failed", 1))

    def test_a_clean_exit_is_unchanged(self):
        out = self.host(0, 1)._stop_child()
        self.assertEqual((out["ok"], out["state"], out["exit_code"]), (True, "stopped", 0))


if __name__ == "__main__":
    unittest.main()
