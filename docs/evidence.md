# Evidence

What has been measured, how to measure it again, and what has not been measured.

## Text that models wrote

The Berkeley Function Calling Leaderboard (BFCL) [publishes](https://github.com/HuanzhiMao/BFCL-Result) what every
model replied and which replies its own code judged to be right. That makes a test that does not depend on parseback:
people wrote the answers, models wrote the replies, and somebody else's code compared them.

For each of these models, [`benchmarks/bfcl.py`](../benchmarks/bfcl.py) derives a `response_template` from its chat
template, reads with it every reply that BFCL says is right, and compares the calls with BFCL's answer. It covers the
categories `simple_python`, `parallel`, `multiple`, `parallel_multiple` and `irrelevance`, where the right answer is not
to call anything.

| Model | Right replies | Read right |
| --- | ---: | ---: |
| [Qwen/Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) | 1,130 | 1,129 |
| [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | 1,133 | 1,133 |
| [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | 1,147 | 1,146 |
| [Salesforce/xLAM-2-32b-fc-r](https://huggingface.co/Salesforce/xLAM-2-32b-fc-r) | 1,141 | 1,141 |
| [Salesforce/xLAM-2-3b-fc-r](https://huggingface.co/Salesforce/xLAM-2-3b-fc-r) | 1,046 | 1,046 |
| [BitAgent/BitAgent-Bounty-8B](https://huggingface.co/BitAgent/BitAgent-Bounty-8B) | 1,117 | 1,117 |
| [Nanbeige/Nanbeige4-3B-Thinking-2511](https://huggingface.co/Nanbeige/Nanbeige4-3B-Thinking-2511) | 1,105 | 1,105 |
| [ibm-granite/granite-4.0-350m](https://huggingface.co/ibm-granite/granite-4.0-350m) | 936 | 935 |
| [ibm-granite/granite-3.2-8b-instruct](https://huggingface.co/ibm-granite/granite-3.2-8b-instruct) | 209 | 209 |
| [katanemo/Arch-Agent-32B](https://huggingface.co/katanemo/Arch-Agent-32B) | 204 | 204 |
| [katanemo/Arch-Agent-3B](https://huggingface.co/katanemo/Arch-Agent-3B) | 173 | 173 |
| **Total** | **9,341** | **9,338** |

About the other three:

- In two, the model wrote a call that is not JSON, such as `{"total_outcomes": 2**3}`, to a question that needed no
  call. BFCL counts that as no call, which is right. The parser of Transformers raises an error.
- In one, the calls are read exactly as the model wrote them. The model passed an empty list, which BFCL's code
  accepts and the simpler comparison of `bfcl.py` does not.

The last three models have fewer replies because BFCL publishes the others already parsed, not as text.

To run it again: `uv run benchmarks/bfcl.py`. It takes the data and the models at fixed commits, and downloads about
16 MB the first time. No model is run.

### What this leaves out

- All of these models write calls as JSON, either in tags or in a list. For formats like the ones of GLM, MiniMax,
  Qwen3 Coder or Gemma 4 there is no such data, so for them there is only the proof by round trip.
- **Models that were left out.** For most models BFCL writes its own prompt and ignores the chat template, so their
  replies say nothing about it. Falcon 3 was left out for another reason: its chat template asks for calls in one form
  and prints them in another, and the model follows what it is asked. Of the replies that BFCL says are right, the
  derived template reads 99 of 1,027 for the 10B model and 45 of 725 for the 3B one. [Limits](limits.md) tells more.

## Engines

[`benchmarks/engines.py`](../benchmarks/engines.py) asks a running engine for tool calls, takes the tokens that the
model wrote, and compares what the engine made of them with what Transformers does. It asks everything twice, for a
whole answer and for a stream. [A workflow](../.github/workflows/engines.yml) runs it on a CPU, with
[Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) and the template
that parseback derives for it.

| Engine | Replies | With calls | With reasoning | Read the same |
| --- | ---: | ---: | ---: | ---: |
| vLLM 0.35.0 | 12 | 10 | 6 | 12 |
| SGLang 1.0.1 | 12 | 10 | 6 | 12 |

The calls have lists, objects, quotes, markup, a tool with a hyphen in its name, and two calls in one reply. Blanks at
the start and the end of the reasoning and the content are not compared.

This is one small model and one format, calls as JSON in tags. There is no CPU image of SGLang 1.0.1, so its source was
installed in the image of 1.0.0.

## Chat templates of real models

[Models](models.md) has the round trip for 89 models. They were picked by hand to cover as many formats and publishers
as possible, and none was left out for its result. The ones that you may miss there need a sign-in or have no chat
template on the Hub.

To run it again: `uv run benchmarks/models.py`. With `--latest` it uses the newest revision of every model.

## Random messages

`tests/test_properties.py` sends random messages through every format of the test suite: text with any symbol, numbers,
and lists and objects inside each other. It only leaves out messages that contain the delimiters of the format.

## Replies that never end

`tests/test_hostile.py` cuts a reply at every token, repeats the last tokens or whitespace from there on, and feeds the
result to the parser in small pieces. No reply of 6,000 characters may take more than a second. The slowest takes less
than 0.2 seconds on a laptop.

## What has not been measured

- TRL with a derived template, from end to end.
- vLLM and SGLang with other models and other formats than the one above, or on a GPU.
- How much better or worse a derived template does than the parser that an engine already has for the same model.
