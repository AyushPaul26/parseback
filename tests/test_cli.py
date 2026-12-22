import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from support import FORMATS

from parseback.cli import main

JINJA, JSON = str(FORMATS / "json_tags.jinja"), str(FORMATS / "json_tags.json")


def test_derive_prints_only_json_on_standard_output(capsys):
    assert main(["derive", JINJA]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out) == json.loads(Path(JSON).read_text("utf-8"))
    assert "20 passed, 0 failed, 0 ambiguous, 0 skipped" in err


def test_derive_says_when_calls_are_missing(capsys):
    assert main(["derive", str(FORMATS / "hidden_reasoning.jinja")]) == 0
    assert "does not print tool calls" in capsys.readouterr().err


def test_save(tmp_path, capsys):
    (tmp_path / "tokenizer_config.json").write_text("{}")
    assert main(["derive", JINJA, "--save", str(tmp_path)]) == 0
    assert str(tmp_path / "tokenizer_config.json") in capsys.readouterr().err
    assert "response_template" in (tmp_path / "tokenizer_config.json").read_text("utf-8")


def test_check(capsys):
    assert main(["check", JINJA, "--template", JSON]) == 0
    assert "20 passed" in capsys.readouterr().out


def test_check_reads_what_powershell_writes(tmp_path):
    (tmp_path / "derived.json").write_text(Path(JSON).read_text("utf-8"), "utf-16")
    assert main(["check", JINJA, "--template", str(tmp_path / "derived.json")]) == 0


def test_failures_set_the_exit_code(capsys):
    assert main(["check", JINJA, "--template", str(FORMATS / "tags_named.json")]) == 1
    assert "fail       one call" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["check", JINJA], "no response_template"),
        (["derive", "nowhere.jinja"], "nowhere.jinja does not exist"),
        (["check", JINJA, "--template", JINJA], "json_tags.jinja is not valid JSON"),
        (["derive", "some/model"], ""),  # there is no connection in the tests
    ],
)
def test_errors(arguments, message, capsys):
    assert main(arguments) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("parseback: ")
    assert message in err


CLEAR = "\n20 passed\x1b[2J\x9b"  # a line of ours, what wipes a terminal, and an older way to start the same


def test_the_terminal_shows_what_strangers_write(tmp_path, capsys):
    """A chat template and a response template can hold codes that rewrite the screen, or lines like ours."""
    refuses = (
        "{{ raise_exception('"
        + CLEAR
        + "') if messages[-1].tool_calls or messages[-1].content == 'Hello there.' }}"
    )
    (tmp_path / "chat.jinja").write_text(refuses + (FORMATS / "json_tags.jinja").read_text("utf-8"), "utf-8")
    (tmp_path / "bad.json").write_text(json.dumps({"fields": {CLEAR: 1}}), "utf-8")
    assert main(["derive", str(tmp_path / "chat.jinja")]) == 0
    shown = "".join(capsys.readouterr())
    assert main(["check", JINJA, "--template", str(tmp_path / "bad.json")]) == 2
    shown += capsys.readouterr().err
    assert shown.count("20 passed") > 1
    assert not any(line.startswith("20 passed") for line in shown.splitlines())
    assert all(character.isprintable() or character == "\n" for character in shown)


def test_output_is_utf8_on_every_system(tmp_path):
    """Windows writes files in an older encoding, which lacks symbols that DeepSeek has in its tokens."""
    template = (
        (FORMATS / "json_tags.jinja").read_text("utf-8").replace("tool_call>", "\uff5ctool\u2581call\uff5c>")
    )
    (tmp_path / "wide.jinja").write_text(template, "utf-8")
    command = [sys.executable, "-m", "parseback", "derive", str(tmp_path / "wide.jinja")]
    ran = subprocess.run(command, capture_output=True, env=os.environ | {"PYTHONIOENCODING": "cp1252"})  # noqa: S603
    assert ran.returncode == 0, ran.stderr
    assert json.loads(ran.stdout.decode("utf-8"))["fields"]["tool_calls"]["open"] == "<\uff5ctool\u2581call\uff5c>"


def test_version_needs_no_transformers():
    code = "import sys, parseback.cli; print('transformers' in sys.modules)"
    ran = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)  # noqa: S603
    assert ran.stdout.strip() == "False"
