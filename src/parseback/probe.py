"""The messages we send through a chat template to learn how it writes things.

Every value is a made-up word that no chat template contains, so finding it in the rendered text tells
exactly where the template put it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .chat import Message

USER, CONTENT, REASONING, RESULT = "zquser", "zqcontent", "zqreasoning", "zqresult"
NAME_A, NAME_B = "zqnamea", "zqnameb"
KEY_1, KEY_2, KEY_3, KEY_N = "zqkeya", "zqkeyb", "zqkeyc", "zqkeyn"
VALUE_1, VALUE_2, VALUE_3, NUMBER = "zqvala", "zqvalb", "zqvalc", 73219
ID = "zqcallid"  # a letter follows, which makes the nine characters that Mistral templates ask for
NAMED_ID = "functions.{name}:{index}"  # the convention of Kimi K2, whose template prints only the id

Call = tuple[str, dict[str, Any]]


def tool(name: str, **properties: str) -> dict[str, Any]:
    parameters = {key: {"type": kind, "description": key} for key, kind in properties.items()}
    schema = {"type": "object", "properties": parameters, "required": list(parameters)}
    return {"type": "function", "function": {"name": name, "description": name, "parameters": schema}}


TOOLS = [
    tool(NAME_A, **{KEY_1: "string", KEY_2: "string"}),
    tool(NAME_B, **{KEY_3: "string", KEY_N: "integer"}),
]
CALL_A: Call = (NAME_A, {KEY_1: VALUE_1, KEY_2: VALUE_2})
CALL_B: Call = (NAME_B, {KEY_3: VALUE_3})
CALL_N: Call = (NAME_B, {KEY_N: NUMBER})


@dataclass(frozen=True)
class Dialect:
    """How messages must be passed for a chat template to print them in full."""

    arguments_as_text: bool = False
    empty_content: str | None = ""
    call_id: str = "{id}"
    empty_reasoning: str | None = None
    needs_result: bool = False  # calls are only printed once their result follows

    def message(self, content: str = "", reasoning: str = "", calls: Sequence[Call] = ()) -> Message:
        message: Message = {"role": "assistant", "content": content or (self.empty_content if calls else "")}
        if reasoning or self.empty_reasoning is not None:
            message["reasoning_content"] = reasoning or self.empty_reasoning
        if calls:
            message["tool_calls"] = [self._call(i, *call) for i, call in enumerate(calls)]
        return message

    def _call(self, index: int, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        written = json.dumps(arguments, ensure_ascii=False) if self.arguments_as_text else arguments
        return {
            "id": self.call_id.format(id=f"{ID}{chr(ord('a') + index)}", name=name, index=index),
            "type": "function",
            "function": {"name": name, "arguments": written},
        }

    def result(self, message: Message, content: str = RESULT) -> Message:
        """The result of the first call of `message`."""
        call = message["tool_calls"][0]
        return {
            "role": "tool",
            "tool_call_id": call["id"],
            "name": call["function"]["name"],
            "content": content,
        }


DIALECTS = [
    Dialect(arguments_as_text, empty_content, call_id, empty_reasoning, needs_result)
    for needs_result in (False, True)
    for empty_reasoning in (None, "")
    for call_id in ("{id}", NAMED_ID)
    for arguments_as_text in (False, True)
    for empty_content in ("", None)
]
