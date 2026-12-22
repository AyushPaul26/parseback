"""Turn what a model writes into a message, all at once and as it comes.

    uv run examples/parse_reply.py

It downloads the tokenizer of Qwen3 0.6B, which is about 16 MB, but no weights: the reply is written here by hand.
"""

from transformers import AutoTokenizer

import parseback

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "The weather in a city, for the next days.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["city"],
            },
        },
    }
]
REPLY = """<think>
The user wants a forecast, so I should call the tool.
</think>

<tool_call>
{"name": "get_weather", "arguments": {"city": "Oslo", "days": 3}}
</tool_call><|im_end|>"""

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
derivation = parseback.derive(tokenizer)
assert derivation.report.ok, derivation.report
tokenizer.response_template = derivation.response_template

messages = [{"role": "user", "content": "Will it rain in Oslo this weekend?"}]
prompt = tokenizer.apply_chat_template(messages, tools=TOOLS, add_generation_prompt=True, tokenize=False)

# All at once.
message = tokenizer.parse_response(REPLY, prefix=prompt, tools=TOOLS)
print(message)

# As it comes. An engine would feed what the model has just written.
parser = tokenizer.get_response_parser(prefix=prompt, tools=TOOLS)
for start in range(0, len(REPLY), 16):
    for event in parser.feed(REPLY[start : start + 16]):
        print(event)
assert parser.finalize()[0] == message
