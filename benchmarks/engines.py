"""Ask a running engine for tool calls, and compare how it reads them with how Transformers reads the same tokens.

    uv run benchmarks/engines.py http://localhost:8000 DIR

DIR has the tokenizer that the engine was started with, from `parseback derive --save DIR`. To start vLLM or
SGLang without a GPU, see .github/workflows/engines.yml.

The exit code is 1 if the engine reads something else, or if the model never called a tool or never reasoned,
because then nothing was proven.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from typing import Any
from urllib.request import Request, urlopen

from transformers import AutoTokenizer


def tool(name: str, **properties: dict[str, Any]) -> dict[str, Any]:
    parameters = {"type": "object", "properties": properties, "required": list(properties)}
    return {"type": "function", "function": {"name": name, "description": name, "parameters": parameters}}


TEXT = {"type": "string"}
WEATHER = tool("get_weather", city=TEXT, days={"type": "integer"})
SEARCH = tool("search-files.v2", pattern=TEXT, folders={"type": "array", "items": TEXT})
EVENT = tool("add_event", title=TEXT, place={"type": "object", "properties": {"city": TEXT, "room": TEXT}})
PING = tool("ping")
QUESTIONS = [
    ("What is the weather in Oslo for the next 3 days? Use the tool.", [WEATHER]),
    (
        "Get the weather for the next 2 days in Oslo and also in São Paulo. Call the tool once for each city.",
        [WEATHER],
    ),
    ('Search for the pattern "</b> *.py" in the folders "src" and "my docs".', [SEARCH, WEATHER]),
    ('Add an event with the title "Ana\'s \\"big\\" day" in room 4 of the Berlin office.', [EVENT]),
    ("Ping the server.", [PING, WEATHER]),
    ("Say hello in one short sentence. Do not use any tool.", [WEATHER]),
]


def post(url: str, body: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The answer, or its pieces when it is streamed."""
    request = Request(
        f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urlopen(request, timeout=600) as response:
        if not body.get("stream"):
            yield json.load(response)
            return
        for line in response:
            data = line.decode().removeprefix("data:").strip()
            if data and data != "[DONE]":
                yield json.loads(data)


def joined(pieces: Iterator[dict[str, Any]]) -> dict[str, Any]:
    """The message that the pieces of a stream add up to."""
    message: dict[str, Any] = {"content": "", "reasoning_content": ""}
    calls: dict[int, dict[str, str]] = {}
    for piece in pieces:
        for choice in piece["choices"]:
            delta = choice["delta"]
            message["content"] += delta.get("content") or ""
            message["reasoning_content"] += delta.get("reasoning_content") or delta.get("reasoning") or ""
            for part in delta.get("tool_calls") or []:
                call = calls.setdefault(part["index"], {"name": "", "arguments": ""})
                for key in call:
                    call[key] += part["function"].get(key) or ""
    return message | {"tool_calls": [{"function": calls[index]} for index in sorted(calls)]}


def plain(message: dict[str, Any]) -> dict[str, Any]:
    """The same for all: the reasoning has three names, and engines send JSON as text, with blanks around."""
    reasoning = next(
        (message[key] for key in ("reasoning_content", "reasoning", "thinking") if message.get(key)), ""
    )
    calls = [call["function"] for call in message.get("tool_calls") or []]
    return {
        "content": (message.get("content") or "").strip(),
        "reasoning": reasoning.strip(),
        "calls": [
            (
                call["name"],
                json.loads(call["arguments"]) if isinstance(call["arguments"], str) else call["arguments"],
            )
            for call in calls
        ],
    }


def main() -> int:
    url, directory = sys.argv[1:]
    tokenizer = AutoTokenizer.from_pretrained(directory)
    with urlopen(f"{url}/v1/models", timeout=60) as response:
        model = json.load(response)["data"][0]["id"]
    wrong = broken = called = reasoned = 0
    for thinking in (True, False):
        for question, tools in QUESTIONS:
            messages = [{"role": "user", "content": question}]
            options = {"enable_thinking": thinking}
            body = {
                "model": model,
                "messages": messages,
                "tools": tools,
                "temperature": 0,
                "max_tokens": 1500,
                "chat_template_kwargs": options,
            }
            [answer] = post(url, body | {"return_token_ids": True})
            choice = answer["choices"][0]
            reply = tokenizer.decode(
                choice.get("token_ids") or choice["response_token_ids"], skip_special_tokens=False
            )
            prompt = tokenizer.apply_chat_template(
                messages, tools=tools, add_generation_prompt=True, tokenize=False, **options
            )
            try:
                expected = plain(tokenizer.parse_response(reply, prefix=prompt, tools=tools))
            except ValueError as error:
                broken += 1
                print(f"broken the model wrote a call that is not valid: {question}")
                print(f"  reply    {reply!r}\n  error    {error}\n  engine   {choice['message']}")
                continue
            called += bool(expected["calls"])
            reasoned += bool(expected["reasoning"])
            whole, streamed = plain(choice["message"]), plain(joined(post(url, body | {"stream": True})))
            ok = whole == expected and streamed == expected
            wrong += not ok
            print(
                f"{'ok' if ok else 'WRONG':6}{len(expected['calls'])} calls, {choice['finish_reason']}: {question}"
            )
            if not ok:
                print(f"  reply    {reply!r}\n  expected {expected}\n  whole    {whole}\n  streamed {streamed}")
    print(f"\n{2 * len(QUESTIONS)} replies: {called} with calls, {reasoned} with reasoning, {broken} not valid")
    print(f"{wrong} read differently")
    return 1 if wrong or not called or not reasoned else 0


if __name__ == "__main__":
    sys.exit(main())
