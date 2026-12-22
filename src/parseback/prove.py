"""Prove a `response_template` by round trip: print a message, parse the text back, compare."""

from __future__ import annotations

import re
import string
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from transformers.utils.chat_parsing import ResponseParser
from transformers.utils.chat_parsing.response_templates import ResponseTemplate, load_response_template

from .chat import ChatFormat, Message, RenderError
from .probe import RESULT, Call, Dialect, tool
from .text import TAG, before, common_end, counterpart, last_tag, shared_start

# A pattern may leave out some letter, such as one that the chat template prints next to a name, so use them all.
LONG_NAME = f"{string.ascii_lowercase}-{string.ascii_uppercase}.{string.digits}"
LONG_KEY = re.sub(r"\W", "_", LONG_NAME)

TOOLS: list[Any] = [
    tool(
        "get_weather",
        city="string",
        days="integer",
        celsius="boolean",
        limit="number",
        tags="array",
        options="object",
    ),
    tool("read_file", path="string"),
    tool(LONG_NAME, **{LONG_KEY: "string"}),
    tool("ping"),
]
# The variables that chat templates use to turn reasoning on and off.
SWITCHES = ("enable_thinking", "thinking")

PARIS: Call = ("get_weather", {"city": "Paris"})
FILE: Call = ("read_file", {"path": "src/main.py"})
THOUGHT = "The user wants facts, so I should look them up."
ANSWER = "Here is what I found."
ROME, SUNNY = "Rome", "Sunny, 21 degrees"  # a call and its result, for the probes that come after them


@dataclass(frozen=True)
class Probe:
    """One assistant message to send through the round trip."""

    name: str
    content: str = ""
    reasoning: str = ""
    calls: Sequence[Call] = ()
    after_tool: bool = False


def _weather(name: str, **arguments: Any) -> Probe:
    return Probe(name, calls=[("get_weather", arguments)])


PROBES = [
    Probe("content", "Hello there."),
    Probe("content with markup", 'Use `a < b && c > d`, {"x": [1, 2]} and "quotes".\n\n- café ☕\n- line two'),
    Probe("reasoning and content", ANSWER, THOUGHT),
    Probe("one call", calls=[PARIS]),
    Probe("call without arguments", calls=[("ping", {})]),
    _weather(
        "typed arguments",
        city="São Paulo",
        days=3,
        celsius=True,
        limit=0.5,
        tags=["a", "b"],
        options={"deep": {"list": [1, False]}},
    ),
    _weather("null inside an argument", options={"unit": None}),
    _weather("keys with symbols", options={"Content-Type": "text/html", "$gt": 3, "First Name": "Ana"}),
    _weather("argument that looks like a call", options={"name": "ping", "arguments": {}}),
    _weather("text with quotes and newlines", city='    a "b"\n\tc \\ d\n'),
    _weather("text with markup", city="<b>x</b> & {y: [z]}, w='v'"),
    _weather("text that looks like a number", city="42"),
    Probe("name with a hyphen and a dot", calls=[(LONG_NAME, {LONG_KEY: "src"})]),
    Probe("two calls", calls=[PARIS, FILE]),
    Probe("three calls, two to the same tool", calls=[PARIS, FILE, ("get_weather", {"city": "Oslo"})]),
    Probe("content and a call", ANSWER, calls=[PARIS]),
    Probe("reasoning and a call", "", THOUGHT, [PARIS]),
    Probe("reasoning, content and calls", ANSWER, THOUGHT, [PARIS, FILE]),
    Probe("content after a tool result", ANSWER, after_tool=True),
    Probe("call after a tool result", calls=[FILE], after_tool=True),
]


@dataclass(frozen=True)
class Outcome:
    """What happened to one probe.

    `status` is one of:

    - "pass": the message came back as it was
    - "fail": it did not
    - "ambiguous": it did not, but no parser could do better, because the chat template prints another message
      with the very same text
    - "skip": the chat template cannot print this message
    """

    probe: str
    status: str
    detail: str = ""


_SEVERITY = ["skip", "pass", "ambiguous", "fail"]


@dataclass(frozen=True)
class Report:
    """The outcome of every probe."""

    outcomes: list[Outcome] = field(default_factory=list)

    def named(self, status: str) -> list[Outcome]:
        return [outcome for outcome in self.outcomes if outcome.status == status]

    @property
    def ok(self) -> bool:
        """Whether something passed and nothing failed."""
        return bool(self.named("pass")) and not self.named("fail")

    def __str__(self) -> str:
        lines = []
        for outcome in self.outcomes:
            lines.append(f"  {outcome.status:<10} {outcome.probe}")
            lines += [f"             {line}" for line in outcome.detail.splitlines()]
        counts = {"passed": "pass", "failed": "fail", "ambiguous": "ambiguous", "skipped": "skip"}
        summary = ", ".join(f"{len(self.named(status))} {word}" for word, status in counts.items())
        return "\n".join([*lines, "", summary])


def modes(chat: ChatFormat, **variables: Any) -> list[dict[str, Any]]:
    """The ways to set up the chat template: as it comes, and with each reasoning switch it reads on and off."""
    switches = [name for name in SWITCHES if name not in variables and re.search(rf"\b{name}\b", chat.template)]
    return [variables, *({**variables, switch: on} for switch in switches for on in (True, False))]


def prove(chat: ChatFormat, response_template: Mapping[str, Any], dialect: Dialect, **variables: Any) -> Report:
    """Send every probe through `chat` and back through `response_template`, and keep the worst of all modes."""
    template = load_response_template(dict(response_template))  # raises ValueError if it is not a valid one
    outcomes: list[Outcome] = []
    for mode in modes(chat, **variables):
        try:
            prover = _Prover(chat, template, dialect, mode)
        except RenderError:
            if mode == variables:
                raise
            continue  # the chat template refuses this mode
        found = [prover.run(probe) for probe in PROBES]
        if outcomes:
            extra = {name: value for name, value in mode.items() if name not in variables}
            label = ", ".join(f"{name}={value}" for name, value in extra.items())
            found = [Outcome(o.probe, o.status, o.detail and f"with {label}, {o.detail}") for o in found]
        pairs = zip(outcomes or found, found, strict=True)
        outcomes = [max(pair, key=lambda outcome: _SEVERITY.index(outcome.status)) for pair in pairs]
    return Report(outcomes)


def _plain(message: Mapping[str, Any]) -> dict[str, Any]:
    """The parts of a message that must survive the round trip, in one spelling."""
    reasoning = next((message[k] for k in ("reasoning_content", "thinking", "reasoning") if message.get(k)), "")
    functions = [call["function"] for call in message.get("tool_calls") or []]
    return {
        "content": (message.get("content") or "").strip(),
        "reasoning": reasoning.strip(),
        "calls": [(function["name"], function["arguments"]) for function in functions],
    }


def _leaves(value: Any) -> set[tuple[type, Any]]:
    """Every value inside `value`, with lists and objects also as the text Python prints for them."""
    if isinstance(value, dict):
        nested = [*value.keys(), *value.values()]
    elif isinstance(value, list):
        nested = value
    else:
        return {(type(value), value)}
    return {(str, str(value))}.union(*map(_leaves, nested))


def _values(message: dict[str, Any]) -> set[tuple[type, Any]]:
    """Every value that a message from `_plain` holds, wherever it is."""
    texts = [message["content"], message["reasoning"], *(name for name, _ in message["calls"])]
    arguments = [value for _, arguments in message["calls"] for value in arguments.values()]
    return {(str, text) for text in texts if text}.union(*map(_leaves, arguments))


class _Prover:
    """Runs probes in one mode of the chat template."""

    def __init__(
        self,
        chat: ChatFormat,
        response_template: ResponseTemplate | dict[str, Any],
        dialect: Dialect,
        mode: dict[str, Any],
    ) -> None:
        self.chat, self.response_template, self.dialect, self.mode = chat, response_template, dialect, mode
        self.stop = ""
        _, _, reply, _ = self.split([{"role": "user", "content": "Hi"}], dialect.message(ANSWER))
        if ANSWER in reply:
            self.stop = reply[reply.rindex(ANSWER) + len(ANSWER) :].strip()

    def render(self, messages: list[Message], **variables: Any) -> str:
        return self.chat.render(messages, TOOLS, **self.mode, **variables)

    def parse(self, prompt: str, chunks: Sequence[str]) -> Message:
        parser = ResponseParser(self.response_template, prefix=prompt, tools=TOOLS)
        for chunk in chunks:
            parser.feed(chunk)
        return parser.finalize()[0]

    # What an engine would see

    def printed(self, context: list[Message], message: Message) -> str:
        """The conversation up to the end of `message`."""
        if self.dialect.needs_result and "tool_calls" in message:
            text = self.render([*context, message, self.dialect.result(message)])
            return text[: text.rindex(RESULT)]
        text, prompt = self.render([*context, message]), self.render(context, add_generation_prompt=True)
        if prompt == self.render(context):  # the template always ends with the next prompt
            text = text.removesuffix(common_end(text, prompt))
        return text

    def split(self, context: list[Message], message: Message) -> tuple[str, str, str, str]:
        """The prompt, the history up to `message`, the text of `message`, and what only the prompt has."""
        prompt, text = self.render(context, add_generation_prompt=True), self.printed(context, message)
        # Past turns may be printed differently from the prompt, so compare what follows the last message.
        asked = context[-1]["content"]
        start, asked_at = (whole.rindex(asked) + len(asked) if asked in whole else 0 for whole in (text, prompt))
        i, j = shared_start(text[start:], prompt[asked_at:], loose=True)
        head, reply, prefilled = text[: start + i], text[start + i :], prompt[asked_at + j :]
        if self.stop and self.stop in reply:
            reply = reply[: reply.index(self.stop) + len(self.stop)]  # generation ends here
        return prompt, head, reply, prefilled

    def closer(self, context: list[Message], prompt: str) -> str:
        """What the model writes to close the reasoning that the prompt opens, or "" if it opens none."""
        try:
            _, _, reply, prefilled = self.split(context, self.dialect.message(ANSWER, THOUGHT))
        except RenderError:
            reply = prefilled = ""
        lead, found, tail = reply.partition(THOUGHT)
        starts_thinking = not lead.strip() and not TAG.search(prefilled)
        if found and ANSWER in tail and (starts_thinking or last_tag(lead) == last_tag(prompt)):
            middle = before(tail, ANSWER)
            tag = TAG.search(middle)
            return tag[0] if tag else middle.strip()
        closer = counterpart(prompt)
        return closer if closer in self.chat.template or counterpart(prefilled) else ""

    def turn(self, context: list[Message], message: Message) -> tuple[str, str]:
        """The prompt an engine would send, and the text the model must write to say `message`."""
        prompt, head, reply, prefilled = self.split(context, message)
        reasoning, closer = message.get("reasoning_content") or "", self.closer(context, prompt)
        if closer and closer not in reply:
            # The history hides the reasoning, but the model still has to close what the prompt opened.
            return prompt, f"{reasoning}\n{closer}\n\n{reply}"
        continues = closer and reply.lstrip().startswith(reasoning)
        if reasoning and reasoning in reply and TAG.search(prefilled) and not continues:
            # The prompt closes the reasoning that this message has, or the reply opens it again.
            return head, reply
        return prompt, reply

    # Running a probe

    def context(self, probe: Probe) -> list[Message]:
        context: list[Message] = [{"role": "user", "content": "What is the weather like?"}]
        if probe.after_tool:
            message = self.dialect.message(calls=[("get_weather", {"city": ROME})])
            context += [message, self.dialect.result(message, SUNNY)]
        return context

    def missing(self, probe: Probe, prompt: str, reply: str) -> str:
        """The part of the conversation that the chat template leaves out of the text, if any."""
        if probe.after_tool and not (ROME in prompt and SUNNY in prompt):
            return "call and the result that come before"
        if probe.content and probe.content.strip() not in reply:
            return "content"
        if probe.reasoning and probe.reasoning not in reply:
            return "reasoning"
        names = [name for name, _ in probe.calls]
        for name, arguments in probe.calls:
            if reply.count(name) < names.count(name) or any(key not in reply for key in arguments):
                return f"call to {name}"
        return ""

    def run(self, probe: Probe) -> Outcome:
        message = self.dialect.message(probe.content, probe.reasoning, probe.calls)
        try:
            prompt, reply = self.turn(self.context(probe), message)
        except RenderError as error:
            return Outcome(probe.name, "skip", str(error))
        if part := self.missing(probe, prompt, reply):
            return Outcome(probe.name, "skip", f"the chat template does not print the {part}")
        expected = {
            "content": probe.content.strip(),
            "reasoning": probe.reasoning,
            "calls": list(probe.calls),
        }
        ways = {
            "in one piece": [reply],
            "without the end-of-turn token": [reply.removesuffix(self.stop)],
            "one character at a time": list(reply),
        }
        for way, chunks in ways.items():
            try:
                parsed = self.parse(prompt, chunks)
                actual = _plain(parsed)
            except Exception as error:  # the parser raises whatever its content parsers raise
                return Outcome(probe.name, "fail", f"parsed {way}: {type(error).__name__}: {error}")
            for part, value in expected.items():
                if actual[part] == value:
                    continue
                if self.alike(probe, expected, actual):
                    detail = f"the chat template prints the same text for {part} {value!r} and {actual[part]!r}"
                    return Outcome(probe.name, "ambiguous", detail)
                return Outcome(
                    probe.name, "fail", f"parsed {way}: expected {part} {value!r}, got {actual[part]!r}"
                )
            # Many formats have no ids, but one that comes back must be right: the next prompt repeats it.
            ids, got = ([call.get("id") for call in one.get("tool_calls") or []] for one in (message, parsed))
            if any(got) and got != ids:
                return Outcome(probe.name, "fail", f"parsed {way}: expected ids {ids!r}, got {got!r}")
        return Outcome(probe.name, "pass")

    def alike(self, probe: Probe, expected: dict[str, Any], actual: dict[str, Any]) -> bool:
        """Whether both messages hold the same values and are printed as the same text."""
        if not _values(actual) <= _values(expected):
            return False
        context = self.context(probe)
        try:
            texts = {self.printed(context, self.dialect.message(**message)) for message in (expected, actual)}
        except RenderError:
            return False
        return len(texts) == 1
