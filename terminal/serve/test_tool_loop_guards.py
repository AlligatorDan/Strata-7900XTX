"""Tests for opt-in agent loop guards (shell_loop_feedback and opencode_idle_guard).

    python -m unittest serve.test_tool_loop_guards -v
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.tool_loop_guards import (  # noqa: E402
    LoopGuard,
    command_key,
    detect_idle_loop,
    guard_opencode_chat,
    idle_streak,
    opencode_idle_guard_setting,
    shell_loop_feedback_setting,
    with_shell_loop_feedback,
)

TOOLS = [{"name": "execute"}, {"name": "shell"}]


def shell_turn(cmd="pwd", tool="bash", field="command", cwd=""):
    return [
        {"role": "assistant", "tool_calls": [{"function": {"name": tool, "arguments": {field: cmd, "workdir": cwd}}}]},
        {"role": "tool", "content": "output"},
    ]


def feedback_notices(messages):
    return [x["content"] for x in messages if x.get("role") == "user" and x.get("content", "").startswith("Agent feedback:")]


def step(cid, name, args, result):
    fn = {"name": name, "arguments": args}
    return [
        {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "function": fn}]},
        {"role": "tool", "tool_call_id": cid, "content": result},
    ]


def background(job="sh_123"):
    return step(
        job,
        "shell",
        {"command": "example", "background": True},
        f"Command moved to the background (shell ID: {job}).\nPID: 42\n"
        "Output is streaming to: example\nYou will be notified automatically when the command finishes.",
    )


def bg_done(job="sh_123"):
    return [{
        "role": "user",
        "content": f'<background-result kind="shell" id="{job}" state="completed">\n'
                   "(no output, exit code 0)\n</background-result>",
    }]


def echoes(n):
    out = []
    for i, value in enumerate(["idle", "end turn", "awaiting", "stop", "done"][:n]):
        out.extend(step(f"c{i}", "execute", {"code": "return " + json.dumps(value) + ";"}, value))
    return out


def endings(n):
    out = []
    for i, value in enumerate(["complete", "end-of-round", "done", "end", "end-of-turn"][:n]):
        pair = step(f"end{i}", "execute", {"code": "return " + json.dumps(value) + ";"}, value)
        pair[0]["content"] = "The package is ready. All done."
        out.extend(pair)
    return out


def wire(messages):
    raw = deepcopy(messages)
    for msg in raw:
        for call in msg.get("tool_calls", []):
            fn = call["function"]
            call["type"] = "function"
            fn["arguments"] = json.dumps(fn["arguments"])
    return raw


def check_idle(messages):
    return idle_streak(wire(messages), messages)


class SettingsTests(unittest.TestCase):
    def test_defaults_off(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_SHELL_LOOP_FEEDBACK", None)
            os.environ.pop("STRATA_OPENCODE_IDLE_GUARD", None)
            self.assertFalse(shell_loop_feedback_setting({}))
            self.assertFalse(opencode_idle_guard_setting({}))

    def test_config_and_env_precedence(self):
        with patch.dict(os.environ, {"STRATA_SHELL_LOOP_FEEDBACK": "1", "STRATA_OPENCODE_IDLE_GUARD": "true"}):
            self.assertTrue(shell_loop_feedback_setting({}))
            self.assertTrue(opencode_idle_guard_setting({}))
            self.assertFalse(shell_loop_feedback_setting({"shell_loop_feedback": False}))
            self.assertFalse(opencode_idle_guard_setting({"opencode_idle_guard": False}))
        with patch.dict(os.environ, {"STRATA_SHELL_LOOP_FEEDBACK": "0", "STRATA_OPENCODE_IDLE_GUARD": "off"}):
            self.assertTrue(shell_loop_feedback_setting({"shell_loop_feedback": True}))
            self.assertTrue(opencode_idle_guard_setting({"opencode_idle_guard": True}))

    def test_invalid_values_raise(self):
        with self.assertRaises(SystemExit):
            shell_loop_feedback_setting({"shell_loop_feedback": "yes"})
        with self.assertRaises(SystemExit):
            opencode_idle_guard_setting({"opencode_idle_guard": 1})
        with patch.dict(os.environ, {"STRATA_SHELL_LOOP_FEEDBACK": "maybe"}):
            with self.assertRaises(SystemExit):
                shell_loop_feedback_setting({})


class LoopGuardTests(unittest.TestCase):
    def alerts(self, cmds):
        g = LoopGuard()
        return [(i, n) for i, c in enumerate(cmds, 1) if (n := g.observe(c))]

    def test_identical(self):
        self.assertEqual([i for i, _ in self.alerts(["x"] * 12)], [3, 4, 6, 10])

    def test_alternation(self):
        a = self.alerts(["edit", "test"] * 4)
        self.assertEqual([(i, n.period) for i, n in a], [(6, 2), (8, 2)])

    def test_long_cycle(self):
        self.assertEqual(self.alerts([str(i) for i in range(14)] * 3)[0][1].period, 14)

    def test_temp_filename_normalization(self):
        seq = [f"echo 42 > /tmp/probe{i}.py && cat /tmp/probe{i}.py" for i in (1, 3, 42)]
        self.assertTrue(self.alerts(seq)[0][1].normalized)
        self.assertNotEqual(command_key("cp /tmp/a1.py /tmp/a1.py"), command_key("cp /tmp/a1.py /tmp/a2.py"))

    def test_progress_no_alert(self):
        self.assertFalse(self.alerts([f"echo {i} > /tmp/probe{i}.py" for i in range(10)]))
        self.assertFalse(self.alerts([f"cat src/a{i}.py" for i in range(10)]))
        self.assertFalse(self.alerts(["edit", "test", "edit", "test", "fix", "test"]))

    def test_reset(self):
        self.assertFalse(self.alerts(["c", "c", None, "c", "c"]))
        self.assertEqual([n.level for _, n in self.alerts(["x"] * 3 + ["y"] * 3)], [1, 1])

    def test_prompt_text(self):
        n = self.alerts(["x"] * 3)[0][1]
        self.assertNotIn("/app", n.message(False))
        self.assertIn("/app", n.message(True))


class ShellFeedbackAdapterTests(unittest.TestCase):
    def test_threshold(self):
        for n in (0, 1, 2):
            m = shell_turn() * n
            self.assertIs(with_shell_loop_feedback(m)[0], m)
        for tool in ("shell", "bash", "Bash", "powershell", "exec_command", "shell_command"):
            m = shell_turn(tool=tool, field="cmd" if tool == "exec_command" else "command") * 3
            old = deepcopy(m)
            r, e = with_shell_loop_feedback(m)
            self.assertEqual(m, old)
            self.assertEqual(e.period, 1)
            self.assertEqual(r[-1]["role"], "user")
            self.assertNotIn("/app", r[-1]["content"])
            self.assertEqual(with_shell_loop_feedback(r)[0], r)

    def test_backoff(self):
        m = shell_turn() * 12
        r, event = with_shell_loop_feedback(m)
        self.assertIsNone(event)
        self.assertEqual(len(feedback_notices(r)), 4)
        self.assertIn("returned to the loop", feedback_notices(r)[-1])
        self.assertEqual(r[:7], with_shell_loop_feedback(m[:6])[0])

    def test_cycle(self):
        r, event = with_shell_loop_feedback((shell_turn("a") + shell_turn("b")) * 3)
        self.assertEqual(event.period, 2)
        self.assertEqual(len(feedback_notices(r)), 1)

    def test_boundaries(self):
        for mid in (
            [{"role": "user", "content": "repeat"}],
            shell_turn(tool="read"),
            shell_turn(cwd="other"),
            shell_turn(tool="powershell"),
            shell_turn(cmd="echo 4"),
            shell_turn(cmd=[]),
        ):
            self.assertFalse(feedback_notices(with_shell_loop_feedback(shell_turn() * 2 + mid + shell_turn() * 2)[0]))
        self.assertFalse(feedback_notices(with_shell_loop_feedback(shell_turn(tool="search") * 5)[0]))

    def test_group(self):
        a, t = shell_turn()
        group = [{"role": "assistant", "tool_calls": a["tool_calls"] * 3}, t, t, t]
        self.assertIsNone(with_shell_loop_feedback(group[:-1])[1])
        self.assertEqual(with_shell_loop_feedback(group)[0][:-1], group)

    def test_readonly_tool_loop(self):
        grep_turn = [
            {"role": "assistant", "tool_calls": [{"function": {"name": "grep", "arguments": {"pattern": "foo", "path": "bar.cu"}}}]},
            {"role": "tool", "content": "matches"},
        ]
        m2 = grep_turn * 2
        self.assertIs(with_shell_loop_feedback(m2)[0], m2)
        r, e = with_shell_loop_feedback(grep_turn * 3)
        self.assertIsNotNone(e)
        self.assertEqual(e.period, 1)
        self.assertIn("read-only tool call", r[-1]["content"])
        # Distinct args do not trigger
        grep_a = [{"role": "assistant", "tool_calls": [{"function": {"name": "grep", "arguments": {"pattern": "a"}}}]}, {"role": "tool", "content": "1"}]
        grep_b = [{"role": "assistant", "tool_calls": [{"function": {"name": "grep", "arguments": {"pattern": "b"}}}]}, {"role": "tool", "content": "2"}]
        grep_c = [{"role": "assistant", "tool_calls": [{"function": {"name": "grep", "arguments": {"pattern": "c"}}}]}, {"role": "tool", "content": "3"}]
        self.assertFalse(feedback_notices(with_shell_loop_feedback(grep_a + grep_b + grep_c)[0]))
        # Shell interleaving breaks a read-only streak
        self.assertFalse(feedback_notices(with_shell_loop_feedback(grep_turn * 2 + shell_turn("pwd") + grep_turn * 2)[0]))
        # Aliases canonicalize together
        gs_turn = [{"role": "assistant", "tool_calls": [{"function": {"name": "grep_search", "arguments": {"pattern": "foo", "path": "bar.cu"}}}]}, {"role": "tool", "content": "matches"}]
        rg_turn = [{"role": "assistant", "tool_calls": [{"function": {"name": "ripgrep", "arguments": {"pattern": "foo", "path": "bar.cu"}}}]}, {"role": "tool", "content": "matches"}]
        self.assertIsNotNone(with_shell_loop_feedback(grep_turn + gs_turn + rg_turn)[1])

    def test_isolation(self):
        with ThreadPoolExecutor(4) as pool:
            a = list(pool.map(lambda n: bool(with_shell_loop_feedback(shell_turn() * n)[1]), [2, 3] * 20))
        self.assertEqual(a, [False, True] * 20)


class OpenCodeIdleGuardTests(unittest.TestCase):
    def test_threshold_and_cutoff(self):
        for n in range(6):
            m = background() + echoes(n)
            old = deepcopy(m)
            req = {"messages": wire(m)}
            converted = m, TOOLS, {}
            out, tools, kw = guard_opencode_chat(req, converted, "auto")
            self.assertEqual(m, old)
            self.assertIs(tools, TOOLS if n <= 3 else None)
            self.assertEqual(len(out), len(m) + (n >= 3))
            if n >= 3:
                self.assertIn("plain-text", out[-1]["content"])
            self.assertIs(kw, converted[2])

    def test_lifecycle(self):
        for prefix in ([], background() + bg_done(), background() + background("sh_456") + bg_done("sh_456") + bg_done()):
            self.assertEqual(check_idle(prefix + echoes(4)), 0)
        self.assertEqual(check_idle(background() + background("sh_456") + bg_done("sh_456") + echoes(4)), 4)
        self.assertEqual(check_idle(background() + echoes(4) + bg_done()), 0)
        for mid in (
            bg_done(),
            [{"role": "user", "content": "new task"}],
            [{"role": "assistant", "content": "Status"}],
            step("c6", "read", {}, "ok"),
            step("c7", "execute", {"code": "return await work()"}, "ok"),
        ):
            self.assertEqual(check_idle(background() + echoes(2) + mid + echoes(4)[4:]), 0)
        self.assertEqual(check_idle(background() + [{"role": "user", "content": "status"}] + echoes(3)), 3)

    def test_after_result(self):
        for prefix in ([], bg_done(), background() + bg_done(), background() + echoes(4) + bg_done()):
            for n in range(6):
                m = prefix + endings(n)
                req = {"messages": wire(m)}
                before = deepcopy(req)
                out, tools, _ = guard_opencode_chat(req, (m, TOOLS, {}), "auto")
                self.assertEqual(before, req)
                self.assertEqual(detect_idle_loop(req["messages"], m), (n, "ending") if n >= 3 else (0, None))
                self.assertIs(tools, TOOLS if n <= 3 else None)
                self.assertEqual(len(out) - len(m), int(n >= 3))
                if n >= 3:
                    self.assertIn("final answer", out[-1]["content"])
                    self.assertNotIn("report its result automatically", out[-1]["content"])
        m = background() + endings(3)
        self.assertEqual(detect_idle_loop(wire(m), m), (3, "waiting"))

    def test_completion_boundaries(self):
        for mid in (bg_done(), [{"role": "user", "content": "Continue"}], step("r", "read", {}, "end")):
            self.assertEqual(check_idle(endings(2) + mid + endings(4)[4:]), 0)
            self.assertEqual(check_idle(endings(4) + mid), 0)
        for value in ("complete the function", "end-to-end", "done.json", "the end", "done with one step"):
            m = endings(2) + step("x", "execute", {"code": "return " + json.dumps(value)}, value)
            self.assertEqual(check_idle(m), 0)
        self.assertEqual(check_idle(echoes(1) + endings(2)), 0)
        self.assertEqual(check_idle(echoes(2) + endings(3)), 4)
        self.assertEqual(check_idle(endings(2) + step("x", "execute", {"code": 'return "END OF TURN."'}, "END OF TURN.")), 3)
        self.assertEqual(check_idle(endings(2) + step("x", "execute", {"code": 'return "done"'}, "error")), 0)

    def test_strict(self):
        m = background() + echoes(3)
        self.assertEqual(check_idle(m[:-1]), 0)
        self.assertEqual(check_idle(m[2:]), 0)
        for code in [
            'work(); return "awaiting";',
            'return "awaiting"; work()',
            "return foo",
            'return "awaiting"+""',
            'return \n"awaiting"',
            r'return "bad\q"',
            123,
        ]:
            x = deepcopy(m)
            x[-2]["tool_calls"][0]["function"]["arguments"]["code"] = code
            self.assertEqual(check_idle(x), 0)
        for index, key, value in [
            (1, "content", "running"),
            (1, "tool_call_id", "x"),
            (-1, "content", "error"),
            (-1, "content", None),
            (-1, "tool_call_id", "mismatch"),
            (-2, "tool_calls", []),
        ]:
            x = deepcopy(m)
            x[index][key] = value
            self.assertEqual(check_idle(x), 0)
        x = deepcopy(m)
        x[-2]["tool_calls"] *= 2
        self.assertEqual(check_idle(x), 0)
        self.assertEqual(check_idle(m[:4] + m[2:4] * 3), 0)
        x = deepcopy(m)
        x[0]["tool_calls"][0]["function"]["arguments"]["background"] = False
        self.assertEqual(check_idle(x), 0)

    def test_exempt(self):
        m = background() + echoes(4)
        for choice, extra in [
            ("auto", {"strata_mcp": True}),
            ("auto", {"response_format": {"type": "json_object"}}),
            ("required", {}),
            ("named", {}),
            ("none", {}),
        ]:
            orig = m, TOOLS, {}
            self.assertIs(guard_opencode_chat({"messages": wire(m), **extra}, orig, choice), orig)
        for tools in (None, [{"name": "shell"}]):
            orig = m, tools, {}
            self.assertIs(guard_opencode_chat({"messages": wire(m)}, orig, "auto"), orig)

    def test_isolation(self):
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(list(pool.map(check_idle, [background() + echoes(4), echoes(4)] * 15)), [4, 0] * 15)


if __name__ == "__main__":
    unittest.main()
