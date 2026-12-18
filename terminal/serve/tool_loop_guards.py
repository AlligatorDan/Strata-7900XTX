"""Opt-in request-local agent loop guards for Strata serve.

Both guards are off by default so the default serving path stays byte-identical:
- ``shell_loop_feedback`` (config bool or ``STRATA_SHELL_LOOP_FEEDBACK=1``):
  detects three consecutive copies of the same shell command or sequence of up
  to 16 shell commands in the supplied conversation history and appends an
  advisory user-role reminder to the prompt without mutating persistent history.
- ``opencode_idle_guard`` (config bool or ``STRATA_OPENCODE_IDLE_GUARD=1``):
  detects repeated OpenCode ``execute`` tool calls that only return a literal
  JSON string (while a background shell job is pending, or repeating completion
  markers such as ``done`` / ``complete`` / ``end-of-turn``). On the 3rd
  consecutive call it appends a plain-text stop reminder; on the 4th+ call it
  also withholds tools for that reply only.
"""
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import os
import re

# ---------------------------------------------------------------------------
# Opt-in config / environment parsing
# ---------------------------------------------------------------------------

_TRUTHY = frozenset(("1", "true", "yes", "on"))
_FALSY = frozenset(("", "0", "false", "no", "off"))


def _bool_setting(cfg: dict, key: str, env_name: str) -> bool:
    val = cfg.get(key)
    if val is None:
        raw = os.environ.get(env_name)
        if raw is None:
            return False
        low = raw.strip().lower()
        if low in _TRUTHY:
            return True
        if low in _FALSY:
            return False
        raise SystemExit(f'[strata] env {env_name} must be 0/1 or true/false, not {raw!r}')
    if not isinstance(val, bool):
        raise SystemExit(f'[strata] config "{key}" must be true or false, not {val!r}')
    return val


def shell_loop_feedback_setting(cfg: dict) -> bool:
    return _bool_setting(cfg, "shell_loop_feedback", "STRATA_SHELL_LOOP_FEEDBACK")


def opencode_idle_guard_setting(cfg: dict) -> bool:
    return _bool_setting(cfg, "opencode_idle_guard", "STRATA_OPENCODE_IDLE_GUARD")


# ---------------------------------------------------------------------------
# Shell command-cycle detector (advisory only, request-local)
# ---------------------------------------------------------------------------

# Numbered temporary files can vary between identical probes. Keep distinct
# filenames distinct within one command, including repeated references.
_TEMP = re.compile(r"(/tmp/[A-Za-z_-]+)([0-9]+)(?=\.[A-Za-z][A-Za-z0-9_]*\b)")

SHELLS = frozenset((
    "bash", "powershell", "pwsh", "shell", "shell_command",
    "exec_command", "run_command", "terminal", "run_terminal_cmd",
))

READONLY_ALIASES = {
    "grep": "grep", "ripgrep": "grep", "grep_search": "grep",
    "read": "read", "read_file": "read",
    "glob": "glob", "find_by_name": "glob",
    "list": "list", "list_dir": "list",
}
READONLY_TOOLS = frozenset(READONLY_ALIASES)


def command_key(command: str) -> str:
    names = {}

    def rename(m):
        return m[1] + "#" + str(names.setdefault(m[0], len(names)))

    normalized = _TEMP.sub(rename, command.strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LoopNotice:
    period: int
    copies: int
    level: int
    normalized: bool

    def message(self, commit_hint: bool = False) -> str:
        pattern = (
            "the same shell command"
            if self.period == 1
            else f"the same sequence of {self.period} shell commands"
        )
        variant = " (ignoring temporary file numbering)" if self.normalized else ""
        action = (
            "Stop repeating this sequence. Identify the last concrete failure, "
            "then use a different diagnostic or make a different change. "
            "Do not keep toggling between two edits or rerunning a hanging test. "
            "If your changes already meet the requirements, finish."
        )
        if self.level > 1:
            action = (
                "You returned to the loop after a warning. Stop the failing experiment. "
                "Review your current changes against the original requirements. "
                "Use a new approach or finish with an honest account of unresolved issues."
            )
        suffix = " Commit your changes in /app before finishing." if commit_hint else ""
        return (
            f"Agent feedback: you issued {pattern} {self.copies} times in a row"
            f"{variant}. {action}{suffix}"
        )


class LoopGuard:
    """One instance per request replay. Advisory only. Observe calls in execution order."""

    def __init__(self):
        self.history = deque(maxlen=48)
        self.previous = None
        self.level = 0
        self.since = 0

    def observe(self, command):
        if not command:
            self.history.clear()
            self.previous = None
            return None
        self.history.append((command_key(command), hashlib.sha256(command.encode()).digest()))
        self.since += 1
        keys = [k for k, _ in self.history]
        for k in range(1, len(keys) // 3 + 1):
            block = keys[-k:]
            if keys[-3 * k:] != block * 3:
                continue
            # Same pattern can match at every offset. Warn at most once per
            # cycle, then back off. A new command breaks the active warning.
            if k > 1 and len(set(block)) == 1:
                continue
            signature = min(tuple(block[i:] + block[:i]) for i in range(k))
            again = self.previous == signature
            if again and self.since < max(k, min(8, 2 ** (self.level - 1))):
                return None
            self.level = min(4, self.level + 1) if again else 1
            self.since = 0
            self.previous = signature
            copies = 3
            while (copies + 1) * k <= len(keys) and keys[-(copies + 1) * k:] == block * (copies + 1):
                copies += 1
            raw = [x for _, x in self.history][-copies * k:]
            return LoopNotice(k, copies, self.level, raw != raw[-k:] * copies)
        self.previous = None
        return None


def shell_key(call):
    fn = call.get("function") if isinstance(call, dict) else None
    if not isinstance(fn, dict):
        return None
    name = fn.get("name")
    args = fn.get("arguments")
    if not isinstance(name, str) or not isinstance(args, dict):
        return None
    name = name.lower()
    if name not in SHELLS:
        return None
    cmd = args.get("command") or args.get("cmd")
    if not isinstance(cmd, str) or not cmd.strip():
        return None
    directory = args.get("workdir") or args.get("cwd") or args.get("working_directory") or ""
    if not isinstance(directory, str):
        return None
    return name + "\0" + directory + "\0" + cmd.strip()


def readonly_tool_key(call):
    """Canonical key for repeated identical read-only inspection calls (grep/read/glob/list)."""
    fn = call.get("function") if isinstance(call, dict) else None
    if not isinstance(fn, dict):
        return None
    name = fn.get("name")
    args = fn.get("arguments")
    if not isinstance(name, str) or not isinstance(args, dict):
        return None
    canon_name = READONLY_ALIASES.get(name.lower())
    if canon_name is None:
        return None
    try:
        canon = json.dumps(args, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    except TypeError:
        return None
    return "ro\0" + canon_name + "\0" + canon


def with_shell_loop_feedback(messages):
    """Replay only supplied history. No shared session state or client mutations."""
    guard = LoopGuard()
    ro_guard = LoopGuard()
    out = []
    i = 0
    latest = None
    while i < len(messages):
        m = messages[i]
        out.append(m)
        i += 1
        calls = m.get("tool_calls") if m.get("role") == "assistant" else None
        if not calls:
            guard = LoopGuard()
            ro_guard = LoopGuard()
            continue
        start = i
        while i < len(messages) and messages[i].get("role") == "tool":
            out.append(messages[i])
            i += 1
        if i - start != len(calls):
            guard = LoopGuard()
            ro_guard = LoopGuard()
            continue
        notice = None
        ro_notice = None
        for call in calls:
            cmd = shell_key(call)
            if cmd:
                ro_guard = LoopGuard()
                ro_notice = None
                notice = guard.observe(cmd) or notice
                continue
            guard = LoopGuard()
            notice = None
            rk = readonly_tool_key(call)
            if rk:
                ro_notice = ro_guard.observe(rk) or ro_notice
            else:
                ro_guard = LoopGuard()
                ro_notice = None
        active = notice or ro_notice
        if active is not None:
            # Existing benchmark/client feedback or a real user turn takes priority.
            if i < len(messages) and messages[i].get("role") in ("user", "system", "developer"):
                continue
            parts = []
            if notice is not None:
                parts.append(notice.message(False))
            if ro_notice is not None:
                pat = (
                    "the same read-only tool call"
                    if ro_notice.period == 1
                    else f"the same sequence of {ro_notice.period} read-only tool calls"
                )
                parts.append(
                    f"Agent feedback: you issued {pat} {ro_notice.copies} times in a row. "
                    "You already have those tool results in context. Stop re-reading or re-grepping "
                    "the same target; synthesize your findings or finish your response now."
                )
            out.append({"role": "user", "content": "\n".join(parts)})
            if i == len(messages):
                latest = active
    return (out if len(out) != len(messages) else messages), latest


# ---------------------------------------------------------------------------
# OpenCode background-shell & completion-echo idle guard (request-local)
# ---------------------------------------------------------------------------

_BG_START = re.compile(r"Command moved to the background \(shell ID: (sh_[A-Za-z0-9_-]+)\)\.\r?\nPID: \d+")
_BG_DONE = re.compile(r'<background-result kind="shell" id="(sh_[A-Za-z0-9_-]+)"')
_LITERAL_RETURN = re.compile(r'\s*return[ \t]*("(?:[^"\\\r\n]|\\.)*")[ \t]*;?\s*')
IDLE_WARN_AT = 3

# Explicit attempts to finish a turn are meaningful even if the job already
# reported completion or the start of the job was compacted out of history.
_END_MARKER = re.compile(
    r"(?:done|complete[d]?|finished|stop|halt|end|end[ _-]+(?:of[ _-]+)?(?:turn|round|response|task|session))"
    r"[.!]?",
    re.IGNORECASE,
)

_END_ADVICE = (
    "Agent feedback: Repeating completion messages and calling execute to return a string "
    "keeps this turn running. End the turn now with a single short plain-text final answer "
    "based on the results already available. Do not call any tool or emit a tool call. "
    "Do not invent a pending job or claim unverified results."
)

_WAIT_ADVICE = (
    "Agent feedback: Repeated execute calls that only return strings do not end your turn. "
    "A background shell job will report its result automatically. "
    "End this turn now with one brief plain-text status update. Do not call any tools, "
    "poll, or claim the job succeeded before its result arrives."
)


def _is_literal_echo(args, result) -> bool:
    if set(args) != {"code"}:
        return False
    code = args["code"]
    if not isinstance(code, str) or len(code) > 1024:
        return False
    match = _LITERAL_RETURN.fullmatch(code)
    if not match:
        return False
    try:
        return json.loads(match[1]) == result
    except ValueError:
        return False


def _matched_pair(raw, messages, i):
    """Accept just one completed call per step, matched by its wire ID."""
    if i < 1:
        return None
    prev, msg = messages[i - 1:i + 1]
    calls = prev.get("tool_calls") or []
    result = msg.get("content")
    if (msg.get("role") != "tool" or prev.get("role") != "assistant"
            or len(calls) != 1 or not isinstance(result, str)):
        return None
    cid = raw[i].get("tool_call_id")
    raw_calls = raw[i - 1].get("tool_calls") or []
    fn = calls[0]["function"]
    args = fn.get("arguments")
    if (not isinstance(cid, str) or not cid or len(raw_calls) != 1
            or raw_calls[0].get("id") != cid or not isinstance(args, dict)):
        return None
    return fn["name"], args, result, cid


def detect_idle_loop(raw, messages):
    """Inspect the tail first. Only look for a pending shell after repeated echoes."""
    if len(raw) != len(messages):
        return 0, None
    i = len(messages) - 1
    ids = set()
    ending = 0
    while (pair := _matched_pair(raw, messages, i)):
        name, args, result, cid = pair
        if name != "execute" or not _is_literal_echo(args, result):
            break
        if cid in ids:
            return 0, None
        if ending == len(ids) and _END_MARKER.fullmatch(result.strip()):
            ending += 1
        ids.add(cid)
        i -= 2
    if len(ids) < IDLE_WARN_AT:
        return 0, None
    done = set()
    for j in range(i, 0, -1):
        msg = messages[j]
        text = msg.get("content")
        if not isinstance(text, str):
            continue
        if msg.get("role") == "user":
            done.update(_BG_DONE.findall(text))
        elif msg.get("role") == "tool" and text.startswith("Command moved to the background"):
            pair = _matched_pair(raw, messages, j)
            if pair and pair[0] == "shell" and pair[1].get("background") is True:
                started = _BG_START.match(text)
                if (started and started[1] not in done
                        and "You will be notified automatically" in text):
                    return len(ids), "waiting"
    if ending >= IDLE_WARN_AT:
        return ending, "ending"
    return 0, None


def idle_streak(raw, messages) -> int:
    return detect_idle_loop(raw, messages)[0]


def guard_opencode_chat(req, converted, choice):
    """Only affect auto-choice Chat Completions. No changes to persistent history."""
    messages, tools, kwargs = converted
    if (choice != "auto" or req.get("strata_mcp") or req.get("response_format")
            or not any(t.get("name") == "execute" for t in tools or [])):
        return converted
    streak, mode = detect_idle_loop(req["messages"], messages)
    if streak < IDLE_WARN_AT:
        return converted
    cutoff = streak > IDLE_WARN_AT
    advice = _END_ADVICE if mode == "ending" else _WAIT_ADVICE
    advice += " Tools are disabled for this reply only." if cutoff else ""
    print(f"[strata] opencode_idle_guard streak={streak} cutoff={cutoff} mode={mode}", flush=True)
    return [*messages, {"role": "user", "content": advice}], None if cutoff else tools, kwargs
