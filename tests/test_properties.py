"""Random messages must survive the round trip through every format."""

import json
from dataclasses import replace

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from support import FORMATS, HAS_PYTHON_CALLS

from parseback import load
from parseback.infer import find_dialect
from parseback.probe import Dialect
from parseback.prove import Probe, _Prover
from parseback.text import TAG, common_end, common_start, shared_start, tokens

# Anything that can be written, with more of the symbols that formats use.
characters = st.characters(exclude_categories=["C"], include_characters="\n\t")
texts = st.text(characters | st.sampled_from("<>[]{}()\"'\\=:,|/&"), max_size=30)
visible = texts.map(str.strip).filter(bool)
keys = st.from_regex(r"[a-z_][a-z0-9_]{0,8}", fullmatch=True)
integers = st.integers(1 - 2**53, 2**53 - 1)  # what JSON can carry safely, and all that the parser takes
floats = st.floats(allow_nan=False, allow_infinity=False)
scalars = st.none() | st.booleans() | integers | floats | texts
values = st.recursive(scalars, lambda some: st.lists(some, max_size=3) | st.dictionaries(keys, some, max_size=3))
weather = st.fixed_dictionaries(
    {},
    optional={
        "city": texts,
        "days": integers,
        "celsius": st.booleans(),
        "limit": floats,
        "tags": st.lists(values, max_size=3),
        "options": st.dictionaries(keys, values, max_size=3),
    },
)
calls = st.tuples(st.just("get_weather"), weather) | st.just(("ping", {}))
probes = st.builds(
    Probe, st.just("random"), visible | st.just(""), visible | st.just(""), st.lists(calls, max_size=3)
)


def _prover(path):
    chat = load(path)
    response_template = json.loads(path.with_suffix(".json").read_text("utf-8"))
    return _Prover(chat, response_template, find_dialect(chat) or Dialect(), {})


PROVERS = {
    path.stem: _prover(path)
    for path in sorted(FORMATS.glob("*.jinja"))
    if path.stem != "python" or HAS_PYTHON_CALLS
}


@pytest.mark.parametrize("name", PROVERS)
@settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])  # a busy computer is not a bug
@given(probe=probes)
def test_round_trip(name, probe):
    # A message that holds the delimiters of the format cannot be told from the format itself.
    written = json.dumps([probe.content, probe.reasoning, probe.calls], ensure_ascii=False)
    assume(not any(tag in PROVERS[name].chat.template for tag in TAG.findall(written)))
    fields = PROVERS[name].response_template["fields"]
    if "reasoning_content" not in fields:
        probe = replace(probe, reasoning="")
    outcome = PROVERS[name].run(probe)
    unprintable = probe.calls and ("tool_calls" not in fields or (name == "json_list" and probe.content))
    assert outcome.status == ("skip" if unprintable else "pass"), outcome.detail


@given(texts, texts)
def test_shared_text(a, b):
    assert "".join(tokens(a)) == a
    start, end = common_start(a, b), common_end(a, b)
    assert a.startswith(start)
    assert b.startswith(start)
    assert a.endswith(end)
    assert b.endswith(end)
    i, j = shared_start(a, b, loose=True)
    assert "".join(a[:i].split()) == "".join(b[:j].split())
