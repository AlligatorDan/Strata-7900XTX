"""serve/test_restore_reasoning.py - an answer sent back without its thinking gets the thinking this server wrote for it
(mock engine, no GPU).

The template keeps a turn's thinking (preserve_thinking), and OpenAI chat clients drop reasoning_content from the
history, so the next prompt left the conversation cache at that turn and the whole answer was read again.

    python -m unittest serve.test_restore_reasoning -v
"""
from __future__ import annotations

import json
import re
import sys
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class RestoreReasoning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "<think>\nmy private plan\n</think>\n\nthe answer", max_context=8192)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.turn_reasoning.clear()

    def chat(self, messages, stream=False):
        req = urllib.request.Request(self.base + "/v1/chat/completions",
                                     data=json.dumps({"messages": messages, "stream": stream}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()
        return self.tok.decode(self.engine.last_prompt)

    def test_dropped_thinking_comes_back(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.svc.turn_reasoning.clear()
                self.chat([{"role": "user", "content": "q1"}], stream)
                prompt = self.chat([{"role": "user", "content": "q1"}, {"role": "assistant", "content": "the answer"},
                                    {"role": "user", "content": "q2"}], stream)
                self.assertIn("<think>\nmy private plan\n</think>\n\nthe answer", prompt)

    def test_client_thinking_and_unknown_answers_stay(self):
        self.chat([{"role": "user", "content": "q1"}])
        prompt = self.chat([{"role": "user", "content": "q1"},
                            {"role": "assistant", "content": "the answer", "reasoning_content": "theirs"},
                            {"role": "user", "content": "q2"}])
        self.assertIn("<think>\ntheirs\n</think>\n\nthe answer", prompt)
        prompt = self.chat([{"role": "user", "content": "q1"}, {"role": "assistant", "content": "another answer"},
                            {"role": "user", "content": "q2"}])
        self.assertIn("<think>\n\n</think>\n\nanother answer", prompt)


class RestoreReasoningSameAnswer(unittest.TestCase):
    """Two replies with the same answer and different thinking: each turn of the history gets its own back (one key
    for both gave the older turn the newer thinking, and the prompt left the cache at the older turn)."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, ["<think>\nplan one\n</think>\n\nok", "<think>\nplan two\n</think>\n\nok"],
                                max_context=8192)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.turn_reasoning.clear()
        self.engine.turns, self.engine.script = 0, self.engine.scripts[0]

    def chat(self, messages):
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps({"messages": messages}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()
        return self.tok.decode(self.engine.last_prompt)

    def test_each_turn_gets_its_own_thinking(self):
        u = lambda s: {"role": "user", "content": s}
        ok = {"role": "assistant", "content": "ok"}
        self.chat([u("first question")])
        self.chat([u("first question"), ok, u("second question")])
        prompt = self.chat([u("first question"), ok, u("second question"), ok, u("third question")])
        one, two = prompt.index("plan one"), prompt.index("plan two")
        self.assertLess(prompt.index("first question"), one)
        self.assertLess(one, prompt.index("second question"))
        self.assertLess(prompt.index("second question"), two)

    def test_a_turn_without_its_own_thinking_gets_none(self):
        u = lambda s: {"role": "user", "content": s}
        ok = {"role": "assistant", "content": "ok"}
        self.chat([u("question x")])   # this reply's thinking is remembered with "question x" before it
        prompt = self.chat([u("question y"), ok, u("question z")])   # an "ok" that no reply here wrote
        self.assertNotIn("plan", prompt)


class RestoreReasoningSameMessage(unittest.TestCase):
    """The same message comes again and gets the same answer with other thinking: a user who says "go on", an agent that
    calls a tool again with the same result.  A turn's thinking stays what it was when the turn was written."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "x", max_context=1 << 20)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.end = self.engine.script[-1:]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def chat(self, messages, plan, answer):
        """One request; the reply thinks `plan`.  -> the plans in its prompt's history, in order."""
        self.engine.script = self.engine.scripts[0] = self.tok.encode(f"<think>\n{plan}\n</think>\n\n{answer}", parse_special=True) + self.end
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps({"messages": messages}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.message = json.loads(r.read())["choices"][0]["message"]
        return re.findall(r"plan [a-z]?\d+", self.tok.decode(self.engine.last_prompt))

    def test_the_same_answer_many_times(self):
        """40 times, more than the 32 replies kept for one answer."""
        history = [{"role": "user", "content": "go on"}]
        for k in range(41):
            self.assertEqual(self.chat(history, f"plan {k}", "same"), [f"plan {j}" for j in range(k)])
            history += [{"role": "assistant", "content": "same"}, {"role": "user", "content": "go on"}]

    def test_a_long_result_in_two_conversations_that_alternate(self):
        """The message is longer than the prompt's end that is kept with a reply; only the start of the two differs."""
        long = "clean tree " * 300
        history = {c: [{"role": "user", "content": f"watch {c}"}, {"role": "assistant", "content": f"watching {c}"},
                       {"role": "user", "content": long}] for c in "ab"}
        for k in range(6):
            for c in "ab":
                self.assertEqual(self.chat(history[c], f"plan {c}{k}", "same"), [f"plan {c}{j}" for j in range(k)])
                history[c] += [{"role": "assistant", "content": "same"}, {"role": "user", "content": long}]

    def test_a_turn_that_had_no_thinking_gets_none(self):
        go, same = {"role": "user", "content": "go on"}, {"role": "assistant", "content": "same"}
        self.chat([go], "plan 0", "same")
        self.assertEqual(self.chat([go, same, go], "", "same"), ["plan 0"])
        self.assertEqual(self.chat([go, same, go, same, go], "plan 2", "same"), ["plan 0"])
        self.assertEqual(self.chat([go, same, go, same, go, same, go], "plan 3", "same"), ["plan 0", "plan 2"])

    def test_a_changed_system_message_requires_fresh_context(self):
        go, same = {"role": "user", "content": "go on"}, {"role": "assistant", "content": "same"}
        day = lambda d, *m: [{"role": "system", "content": f"Today is day {d}."}, *m]
        self.chat(day(1, go), "plan 0", "same")
        self.assertEqual(self.chat(day(1, go, same, go), "plan 1", "same"), ["plan 0"])
        self.assertEqual(self.chat(day(2, go, same, go, same, go), "plan 2", "same"), [])


class RestoreReasoningToolCall(unittest.TestCase):
    """A tool-call turn has no answer text: its thinking is found by the call (name and arguments)."""
    TOOLS = [{"type": "function", "function": {"name": "get", "description": "d",
                                               "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "<think>\nplan the call\n</think>\n\n<tool_call>\n<function=get>\n<parameter=q>\nx\n"
                                         "</parameter>\n</function>\n</tool_call>", max_context=8192)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def chat(self, messages):
        req = urllib.request.Request(self.base + "/v1/chat/completions",
                                     data=json.dumps({"messages": messages, "tools": self.TOOLS}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            body = json.loads(r.read())
        return body, self.tok.decode(self.engine.last_prompt)

    def test_tool_call_turn_gets_its_thinking(self):
        body, _ = self.chat([{"role": "user", "content": "find x"}])
        calls = body["choices"][0]["message"]["tool_calls"]
        _, prompt = self.chat([{"role": "user", "content": "find x"},
                               {"role": "assistant", "content": None, "tool_calls": calls},
                               {"role": "tool", "tool_call_id": calls[0]["id"], "content": "x is 1"}])
        self.assertIn("<think>\nplan the call\n</think>", prompt)

    def test_canonicalized_tool_args_and_reordered_parallel_calls(self):
        # Stringified scalars, integral floats (1.0/1e2/-0.0), & nested JSON strings match; non-finite stays distinct.
        k_written = Service._answer_key("", [
            {"name": "read", "arguments": {"limit": 100, "offset": 0, "verbose": True, "meta": {"a": 1}}},
            {"name": "grep", "arguments": {"pattern": "foo", "count": 3}},
        ])
        k_client = Service._answer_key("", [
            {"function": {"name": "grep", "arguments": json.dumps({"pattern": "foo", "count": "3.0"})}},
            {"function": {"name": "read", "arguments": json.dumps({"limit": "1e2", "offset": -0.0, "verbose": "true", "meta": '{"a": "1.0"}'})}},
        ])
        self.assertEqual(k_written, k_client)
        self.assertNotEqual(
            Service._answer_key("", [{"name": "x", "arguments": {"v": "1e999"}}]),
            Service._answer_key("", [{"name": "x", "arguments": {"v": "1e1000"}}]),
        )

    def test_tool_only_predecessor_restores_reasoning(self):
        # Supports both Qwen <function=...> and Muse Glimmer ATEM <atem:invoke name="..."> and prevents arg cross-leak!
        written_empty = [("<tool_call>\n<function=grep>\n</function>\n</tool_call>\n<|im_end|>\n", "empty plan")]
        before_empty = {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "grep", "arguments": "{}"}}]}
        self.assertEqual(Service._reasoning_for(written_empty, before_empty), "empty plan")
        before_other = {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "write", "arguments": "{}"}}]}
        self.assertIsNone(Service._reasoning_for(written_empty, before_other))

        # ATEM format + >256-char tool call + strict argument isolation (alpha != beta) + malformed tool_calls guard!
        long_pad = "x" * 300
        written_atem = [(f'<atem:invoke name="grep"><atem:parameter name="pad">{long_pad}</atem:parameter><atem:parameter name="q">alpha</atem:parameter></atem:invoke><|end|>', "alpha plan")]
        before_alpha = {"role": "assistant", "content": "checking...", "tool_calls": [{"function": {"name": "grep", "arguments": json.dumps({"pad": long_pad, "q": "alpha"})}}]}
        before_beta = {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "grep", "arguments": json.dumps({"q": "beta"})}}]}
        before_bad = {"role": "assistant", "content": None, "tool_calls": {"name": "grep"}}
        self.assertEqual(Service._reasoning_for(written_atem, before_alpha), "alpha plan")
        self.assertIsNone(Service._reasoning_for(written_atem, before_beta))
        self.assertIsNone(Service._reasoning_for(written_atem, before_bad))

    def test_no_thinking_reply_suppresses_false_warning(self):
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            # First store one real reasoned turn so recent_reasoning is non-empty
            self.svc._remember_reasoning([1, 2, 3], True, "other reply", [], "some plan")
            # Now record a legitimate no-thinking reply
            self.svc._remember_reasoning([4, 5, 6], True, "direct answer", [], "")
            msgs = [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "direct answer"},
                {"role": "user", "content": "next"},
            ]
            self.svc._restore_reasoning(msgs, log=True)
        out = buf.getvalue()
        self.assertNotIn("reasoning not remembered", out)
        self.assertNotIn("reasoning not restored", out)
        self.assertNotIn("reasoning_content", msgs[1])

    def test_jinja_escaped_tail_and_prev_assistant_fallback_and_key_hit_log(self):
        import io
        from contextlib import redirect_stdout
        # Muse Jinja escapes <| -> < | and <image> -> < image>; tool outputs can have >160 trailing wrapper chars.
        written = [("<tool_output>saw < |end|> and < image> ok" + (" " * 220) + "<|end|>", "escaped plan")]
        before_tool = {"role": "tool", "content": "saw <|end|> and <image> ok"}
        self.assertEqual(Service._reasoning_for(written, before_tool), "escaped plan")

        # Image-only / empty tool output falls back to prev_assistant tool_calls.
        written_img = [('<atem:invoke name="read"><atem:parameter name="path">chart.png</atem:parameter></atem:invoke><|end|><tool_output><image></tool_output>', "vision plan")]
        before_img_tool = {"role": "tool", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}]}
        prev_asst = {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "read", "arguments": '{"path": "chart.png"}'}}]}
        self.assertEqual(Service._reasoning_for(written_img, before_img_tool, prev_assistant=prev_asst), "vision plan")

        # Key-hit predecessor-miss logs clearly instead of printing a confusing 0-diff nearest key.
        self.svc.recent_reasoning.clear()
        self.svc.recent_no_thinking.clear()
        self.svc.recent_reasoning["exact answer"] = [("prompt ending alpha", "plan alpha")]
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.svc._restore_reasoning([
                {"role": "user", "content": "completely different beta"},
                {"role": "assistant", "content": "exact answer"},
                {"role": "user", "content": "follow up"},
            ], log=True)
        self.assertIn("matched a stored key", buf.getvalue())
        self.assertIn("predecessor context did not match", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
