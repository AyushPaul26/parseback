"""Things that real chat templates do, each cut down to a few lines and named after a model that does it."""

import pytest
from support import FORMATS, JSON_CALL, chatml, endless

from parseback import ChatFormat, derive
from parseback.prove import PROBES

CHANNELS = (FORMATS / "json_channels.jinja").read_text("utf-8")
WITH_REASONING = [probe.name for probe in PROBES if probe.reasoning]
WITH_BOTH = ["content and a call", "reasoning, content and calls"]
THINK = "{% if message.reasoning_content %}<think>{{ message.reasoning_content }}</think>{% endif %}"

# A chat template, and the probes that it cannot print or that nobody could read back.
QUIRKS = {
    "QwQ: the prompt can skip a reasoning that the history never shows": (
        chatml(JSON_CALL, prompt="<think>\n\n</think>\n\n"),
        dict.fromkeys(WITH_REASONING, "skip"),
    ),
    "DeepSeek V3.1: the history shows an empty reasoning": (
        chatml(JSON_CALL, reasoning="<think></think>"),
        dict.fromkeys(WITH_REASONING, "skip"),
    ),
    "Command R7B: reasoning is only printed before a call": (
        chatml(JSON_CALL, reasoning="{% if message.tool_calls %}" + THINK + "{% endif %}"),
        {"reasoning and content": "skip"},
    ),
    "Apriel: the prompt opens the reasoning, and the history only closes it": (
        chatml(
            JSON_CALL,
            reasoning="{% if message.reasoning_content %}{{ message.reasoning_content }}</think>{% endif %}",
            prompt="<think>\n",
        ),
        {},
    ),
    "Ring mini: the prompt opens a reasoning that the history never mentions": (
        chatml(JSON_CALL, prompt="<think>\n"),
        {},
    ),
    "dots: neither calls nor their results are printed": (
        ChatFormat(
            "{% for message in messages if message.role != 'tool' %}"
            "<|{{ message.role }}|>{{ message.content }}<|end|>{% endfor %}"
            "{% if add_generation_prompt and messages[-1].role == 'user' %}<|assistant|>{% endif %}"
        ),
        {probe.name: "skip" for probe in PROBES if probe.reasoning or probe.calls or probe.after_tool},
    ),
    "Kimi K3: the reasoning has a header, and is always there": (
        chatml(
            JSON_CALL,
            reasoning="<|open|>think<|sep|>{{ message.reasoning_content or '' }}<|close|>think<|sep|>",
            prompt="<|open|>think<|sep|>",
        ),
        {},
    ),
    "Hunyuan: content has tags, but not next to a call": (
        chatml(
            JSON_CALL,
            content="{% if message.tool_calls %}{{ message.content }}"
            "{% else %}<answer>\n{{ message.content }}\n</answer>{% endif %}",
        ),
        dict.fromkeys(WITH_REASONING, "skip"),
    ),
    "gpt-oss: content next to a call is printed as reasoning": (
        ChatFormat(
            "{% for m in messages if m.content and m.reasoning_content and m.tool_calls %}"
            "{{ raise_exception('Content or reasoning, but not both.') }}{% endfor %}"
            + CHANNELS.replace(
                "'<|start|>assistant<|channel|>final<|message|>' + message.content",
                "'<|start|>assistant<|channel|>' + ('analysis' if message.tool_calls else 'final')"
                " + '<|message|>' + message.content",
            )
        ),
        {"content and a call": "ambiguous", "reasoning, content and calls": "skip"},
    ),
    "llm-jp: the last call ends like a turn, and the others like a message": (
        ChatFormat(CHANNELS.replace("tojson + '<|call|>'", "tojson + ('<|call|>' if loop.last else '<|end|>')")),
        {},
    ),
    "Phi-4 mini: the text always ends with the next prompt": (
        ChatFormat(chatml(JSON_CALL).template.replace("{% if add_generation_prompt %}", "{% if true %}")),
        dict.fromkeys(WITH_REASONING, "skip"),
    ),
    "Mistral Small 3.2: the id of the call goes next to the name": (
        chatml("[CALL]{{ f.name }}[ID]{{ call.id }}[ARGS]{{ f.arguments | tojson }}"),
        dict.fromkeys(WITH_REASONING, "skip"),
    ),
    "MiniCPM 5: values with markup are quoted": (
        chatml(
            '<call name="{{ f.name }}">{% for k, v in f.arguments | items %}'
            '{% set v = v if v is string else v | tojson %}<arg name="{{ k }}">'
            "{% if '<' in v or '&' in v %}<![CDATA[{{ v }}]]>{% else %}{{ v }}{% endif %}</arg>{% endfor %}</call>"
        ),
        dict.fromkeys(WITH_REASONING, "skip"),
    ),
    "Nemotron Nano: calls are only printed once there is a result": (
        ChatFormat(
            "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}"
            "{% if not loop.last %}{% for call in message.tool_calls or [] %}{% set f = call.function %}"
            + JSON_CALL
            + "{% endfor %}{% endif %}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        ),
        dict.fromkeys(WITH_REASONING, "skip"),
    ),
    "Llama 3.1: content next to a call is dropped": (
        chatml(JSON_CALL, content="{% if not message.tool_calls %}{{ message.content }}{% endif %}"),
        dict.fromkeys([*WITH_REASONING, *WITH_BOTH], "skip"),
    ),
    "a switch that no conversation can turn on": (
        chatml(JSON_CALL, content="{{ message.content if not enable_thinking else raise_exception('No.') }}"),
        dict.fromkeys(WITH_REASONING, "skip"),
    ),
    "a switch that does not go with calls": (
        chatml(JSON_CALL + "{% if enable_thinking %}{{ raise_exception('It cannot think.') }}{% endif %}"),
        dict.fromkeys(WITH_REASONING, "skip"),
    ),
    "reasoning that is refused, not ignored": (
        chatml(JSON_CALL, reasoning="{% if message.reasoning_content %}{{ raise_exception('No.') }}{% endif %}"),
        dict.fromkeys(WITH_REASONING, "skip"),
    ),
}


@pytest.mark.parametrize("quirk", QUIRKS)
def test_quirk(quirk):
    chat, exceptions = QUIRKS[quirk]
    derivation = derive(chat)
    report = derivation.report
    assert not endless(derivation.response_template)
    statuses = {outcome.probe: outcome.status for outcome in report.outcomes}
    assert statuses == {probe.name: exceptions.get(probe.name, "pass") for probe in PROBES}, str(report)


@pytest.mark.parametrize("quirk", [quirk for quirk in QUIRKS if quirk.startswith(("QwQ", "DeepSeek"))])
def test_reasoning_that_the_history_hides(quirk):
    """The model still writes it, so the delimiters that the template shows must be enough to read it."""
    fields = derive(QUIRKS[quirk][0]).response_template["fields"]
    assert fields["reasoning_content"] == {"open": "<think>", "close": "</think>", "content": "text"}
