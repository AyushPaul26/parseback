"""Find where a reply starts, and how its reasoning and its content are delimited."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .chat import ChatFormat, Message, RenderError
from .probe import CALL_A, CONTENT, NAME_A, REASONING, RESULT, TOOLS, USER, Dialect
from .text import (
    TAG,
    after,
    before,
    between,
    common_end,
    common_start,
    counterpart,
    cut,
    delimiters,
    last_tag,
    unique,
)


class Underivable(ValueError):
    """The chat template writes something that no `response_template` we know how to build can read."""


@dataclass(frozen=True)
class Layout:
    """The delimiters of everything in a reply but its tool calls."""

    anchors: list[str]  # what a reply starts after
    reasoning: tuple[str, str] | None  # what opens it and what closes it
    openers: list[str]  # of the content; none if content is all the text that no other field takes
    closers: list[str]  # of the content, besides `stops`
    stops: list[str]  # what ends the turn


@dataclass(frozen=True)
class _Renders:
    """What the chat template prints after a user message, in the few conversations that tell its layout.

    A conversation that the template refuses, or that it does not print in full, is an empty string.
    """

    bare: str  # nothing
    prompt: str  # the generation prompt
    reply: str  # a message with content
    thought: str  # a message with reasoning
    next_mark: str  # what follows the reasoning in `thought`
    called: str  # a message with a tool call
    followed: str  # a message with content and a tool call
    resumed: str  # the generation prompt after the result of a tool call


def after_user(text: str) -> str:
    """What the chat template prints after the user message."""
    if USER not in text:
        raise Underivable("the template does not print the user's message")
    return after(text, USER)


def read_layout(chat: ChatFormat, dialect: Dialect, **variables: Any) -> Layout:
    seen = _render(chat, dialect, **variables)
    anchor = _anchor(seen)
    reasoning = _reasoning(seen, anchor, chat.template)
    anchor = _trimmed(anchor, reasoning, seen)
    if not anchor or anchor not in seen.prompt or anchor not in seen.reply:
        raise Underivable("nothing in the prompt marks where the assistant's reply starts")

    anchors = [anchor]
    openers, closers = _content(seen, anchor, reasoning)
    if RESULT in seen.resumed and anchor not in after(seen.resumed, RESULT):
        # The prompt has no header after a result, but the history, and so the model, may write one.
        anchors.append(last_tag(cut(after(seen.resumed, RESULT), reasoning or ())))
        closers.append(anchor.strip())
    stops = [*_stops(seen, anchor), chat.special_tokens.get("eos_token", "")]
    return Layout(unique(anchors), reasoning, openers, closers, unique(stops))


def _render(chat: ChatFormat, dialect: Dialect, **variables: Any) -> _Renders:
    def render(*messages: Message, **extra: Any) -> str:
        conversation = [{"role": "user", "content": USER}, *messages]
        return after_user(chat.render(conversation, TOOLS, **variables, **extra))

    def attempt(*messages: Message, needs: tuple[str, str] = ("", ""), **extra: Any) -> str:
        try:
            text = render(*messages, **extra)
        except RenderError:
            return ""
        return text if needs[0] in text and needs[1] in after(text, needs[0]) else ""

    reply = render(dialect.message(CONTENT))
    if CONTENT not in reply:
        raise Underivable("the template does not print the assistant's content")
    # Some templates only keep reasoning that led to a tool call.
    thought = attempt(dialect.message(CONTENT, REASONING), needs=(REASONING, CONTENT))
    acted = "" if thought else attempt(dialect.message("", REASONING, [CALL_A]), needs=(REASONING, NAME_A))
    call = dialect.message(calls=[CALL_A])
    return _Renders(
        bare=render(),
        prompt=render(add_generation_prompt=True),
        reply=reply,
        thought=thought or acted,
        next_mark=CONTENT if thought else NAME_A,
        called=attempt(call),
        followed=attempt(dialect.message(CONTENT, calls=[CALL_A]), needs=(CONTENT, NAME_A)),
        resumed=attempt(call, dialect.result(call), add_generation_prompt=True),
    )


def _anchor(seen: _Renders) -> str:
    """What the generation prompt adds that is also in the history."""
    header = common_start(seen.prompt, before(seen.reply, CONTENT), loose=True)
    if seen.thought:
        header = common_start(header, before(seen.thought, REASONING), loose=True)
    anchor = header[len(seen.bare) :].lstrip() if header.startswith(seen.bare) else ""
    return anchor if anchor.strip() else last_tag(header)


def _trimmed(anchor: str, reasoning: tuple[str, str] | None, seen: _Renders) -> str:
    """`anchor` without the reasoning that the prompt opens, and without whitespace that comes and goes."""
    for delimiter in reasoning or ():
        if anchor.find(delimiter) > 0:
            anchor = before(anchor, delimiter)
    texts = [text for text in (seen.prompt, seen.reply, seen.thought, seen.called) if text]
    return anchor if all(anchor in text for text in texts) else anchor.strip()


# --- reasoning --------------------------------------------------------------------------------------


def _reasoning(seen: _Renders, anchor: str, template: str) -> tuple[str, str] | None:
    prefilled = after(seen.prompt, anchor).strip() if anchor in seen.prompt else ""
    if seen.thought:
        return _printed_reasoning(seen, anchor, prefilled)
    # The template never prints the reasoning, but it may still show its delimiters.
    tags = TAG.findall(prefilled)
    if len(tags) == 2 and prefilled.endswith(tags[1]) and prefilled not in seen.reply:
        return prefilled.removesuffix(tags[1]).strip(), tags[1]  # the prompt closes it at once, to skip it
    if block := re.search(r"<([^<>/\s]+)>\s*</\1>\s*$", before(seen.reply, CONTENT)):
        return f"<{block[1]}>", f"</{block[1]}>"
    if len(tags) == 1 and (closer := counterpart(prefilled)):
        return prefilled, closer
    if "</think>" in template:
        return "<think>", "</think>"
    if prefilled and prefilled not in seen.reply:
        raise Underivable(
            f"the prompt ends with {prefilled!r}, and the template does not show how the model goes on"
        )
    return None


def _printed_reasoning(seen: _Renders, anchor: str, prefilled: str) -> tuple[str, str]:
    head, tail = before(seen.thought, REASONING), between(seen.thought, REASONING, seen.next_mark)
    opener = after(head, anchor).strip() if anchor in head else ""
    opener = opener or _prefilled_opener(anchor, prefilled, tail.strip())

    first_tag, tag = TAG.search(opener), TAG.match(tail.strip())
    again = tail.find(first_tag[0]) if first_tag else -1
    reply_head = before(seen.reply, CONTENT)
    content_opener = after(reply_head, anchor) if anchor in reply_head else ""
    if seen.next_mark != CONTENT:
        closer = tag[0] if tag else tail
    elif content_opener.strip() and tail.endswith(content_opener) and tail.strip() != content_opener.strip():
        closer = tail.removesuffix(content_opener)
    else:
        closer = tail[:again] if again > 0 else tail  # what opened the reasoning also opens the content
    closer = closer.strip()
    if closer != anchor.strip():
        closer = closer.removesuffix(anchor.strip()).strip()
    if not closer:
        raise Underivable("nothing separates the reasoning from what follows it")
    return opener, closer


def _prefilled_opener(anchor: str, prefilled: str, tail: str) -> str:
    """The opener of a reasoning that the prompt opens itself: right after the anchor, or inside it."""
    tag = TAG.match(tail)
    pair = tag[0].replace("/", "", 1) if tag else ""
    if tag and pair != tag[0] and pair in anchor:
        return pair
    if prefilled and not tail.startswith(prefilled):
        return prefilled
    named = re.search(rf"(?:{TAG.pattern})\s*\w+\s*(?:{TAG.pattern})\s*$", anchor)
    return named[0].strip() if named else last_tag(anchor)


# --- content ----------------------------------------------------------------------------------------


def _opening(text: str, anchor: str, reasoning: tuple[str, str] | None) -> str:
    """What the template writes between the start of the reply and its content, reasoning aside."""
    head = before(text, CONTENT)
    opening = after(head, anchor).strip() if anchor in head else ""
    if reasoning:
        opener, closer = map(re.escape, reasoning)
        opening = re.sub(rf"^(?:{opener}\s*)?{closer}\s*", "", opening)
    return opening


def _content(seen: _Renders, anchor: str, reasoning: tuple[str, str] | None) -> tuple[list[str], list[str]]:
    """What opens the content, if anything does, and what closes it besides the end of the turn."""
    thinking = reasoning[0] if reasoning else ""
    closers = [reasoning[1]] if reasoning and (reasoning[1] in seen.prompt or reasoning[1] in seen.reply) else []
    opener = _opening(seen.reply, anchor, reasoning)
    if opener == thinking:
        opener = ""  # the prompt opens the reasoning, and the history forgets to close it
    if not opener or not seen.followed:
        return unique([opener]), closers
    other = _opening(seen.followed, anchor, reasoning)
    if not other:
        return [], [*closers, opener]  # it is only there when no call follows
    if other == thinking:
        return [opener], closers  # content is printed as reasoning when a call follows
    return unique([opener, other]), TAG.findall(between(seen.followed, CONTENT, NAME_A))[:1]


def _stops(seen: _Renders, anchor: str) -> list[str]:
    """What follows the content up to the end of the turn, one delimiter at a time."""
    tail = after(seen.reply, CONTENT)
    next_prompt = common_end(tail, seen.prompt) if seen.bare == seen.prompt else ""
    if anchor in next_prompt:  # some templates always end with the next prompt
        tail = tail.removesuffix(next_prompt) + before(next_prompt, anchor)
    closer = common_start(tail, after(seen.followed, CONTENT)) if seen.followed else ""
    return [*delimiters(closer), *delimiters(tail.removeprefix(closer))]
