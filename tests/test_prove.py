"""The proof is only worth something if it notices what is wrong."""

import json

import pytest
from support import FORMATS, UNREADABLE, chatml

from parseback import ChatFormat, check, derive


def damaged(name, damage):
    """The report on a response template that was right until `damage` changed it."""
    response_template = json.loads((FORMATS / f"{name}.json").read_text("utf-8"))
    damage(response_template["fields"], response_template)
    return check(FORMATS / f"{name}.jinja", response_template)


def failed(report):
    assert not report.ok
    return {outcome.probe for outcome in report.named("fail")}


def test_names_that_are_not_words():
    def damage(fields, _):
        fields["tool_calls"]["open_pattern"] = r"<\|tool_call>call:(?P<name>\w+)"

    assert failed(damaged("braces", damage)) == {"name with a hyphen and a dot", *UNREADABLE["braces"]}


@pytest.mark.parametrize("left_out", ["j", "Q", "7"])
def test_names_without_some_letter(left_out):
    def damage(fields, _):
        fields["tool_calls"]["open_pattern"] = rf"\[TOOL_CALLS\](?P<name>[^\s{left_out}\[]+)\[ARGS\]"

    assert failed(damaged("json_named", damage)) == {"name with a hyphen and a dot"}


@pytest.mark.parametrize("left_out", ["j", "Q", "7"])
def test_keys_without_some_letter(left_out):
    def damage(fields, _):
        arguments = fields["tool_calls"]["content_args"]
        arguments["tag_pattern"] = arguments["tag_pattern"].replace(r"[^\n>]", rf"[^\n{left_out}>]")

    assert failed(damaged("tags_named", damage)) == {"name with a hyphen and a dot"}


def test_ids_that_are_cut():
    """The next prompt needs them back."""
    chat = chatml("[CALL]{{ f.name }}[ID]{{ call.id }}[ARGS]{{ f.arguments | tojson }}")
    response_template = derive(chat).response_template
    calls = response_template["fields"]["tool_calls"]
    assert check(chat, response_template).ok
    calls["open_pattern"] = calls["open_pattern"].replace("(?P<id>", ".(?P<id>")
    report = check(chat, response_template)
    assert "one call" in failed(report)
    assert "expected ids ['zqcallida'], got ['qcallida']" in str(report)


def test_only_the_last_call_survives():
    def damage(fields, _):
        del fields["tool_calls"]["repeats"]

    assert {"two calls", "three calls, two to the same tool"} <= failed(damaged("json_tags", damage))


def test_text_between_calls_replaces_the_content():
    def damage(fields, _):
        del fields["content"]["repeats"], fields["content"]["join"]

    assert failed(damaged("json_tags", damage)) == {"reasoning, content and calls"}


def test_reasoning_ends_up_in_the_content():
    def damage(fields, _):
        del fields["reasoning_content"]

    report = damaged("json_tags", damage)
    assert "reasoning and content" in failed(report)
    # Plain content is only wrong when the prompt writes an empty reasoning, so the report says when that is.
    content = next(outcome for outcome in report.outcomes if outcome.probe == "content")
    assert content.detail.startswith("with enable_thinking=False, parsed in one piece")


def test_replies_after_a_tool_result_have_another_anchor():
    def damage(_, response_template):
        response_template["start_anchor"] = "[/INST]"

    assert failed(damaged("json_named", damage)) == {
        "content after a tool result",
        "call after a tool result",
    }


def test_arguments_that_end_too_soon():
    def damage(fields, _):
        fields["tool_calls"]["content_args"]["tag_pattern"] = r"<parameter=(?P<key>\w+)>\s*(?P<value>[^<]*?)\s*</"

    failures = failed(damaged("tags_named", damage))
    assert {"text with markup", "text with quotes and newlines"} <= failures
    assert "one call" not in failures


def test_failures_say_what_was_expected():
    def damage(fields, _):
        fields["tool_calls"]["transform"]["function"]["arguments"] = {}

    outcome = next(o for o in damaged("json_tags", damage).outcomes if o.probe == "one call")
    assert outcome.status == "fail"
    assert "expected calls [('get_weather', {'city': 'Paris'})], got [('get_weather', {})]" in outcome.detail


@pytest.mark.parametrize("response_template", [{}, {"fields": {"content": {"content": "no such parser"}}}])
def test_not_a_response_template(response_template):
    with pytest.raises(ValueError, match=r"."):
        check(FORMATS / "json_tags.jinja", response_template)


def test_what_nobody_could_read_is_not_a_failure():
    """Printing a list as `['a', 'b']` makes it equal to a piece of text."""
    template = (FORMATS / "tags_named.jinja").read_text("utf-8")
    vague = ChatFormat(template.replace("value if value is string else value | tojson", "value"))
    report = derive(vague).report
    assert report.ok
    assert "typed arguments" in {outcome.probe for outcome in report.named("ambiguous")}
    assert "prints the same text for calls" in str(report)


def test_nothing_to_check():
    with pytest.raises(LookupError, match="no response_template"):
        check(FORMATS / "json_tags.jinja")
