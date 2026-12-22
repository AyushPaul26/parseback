"""Chat templates come from many places, and must be read from all of them as Transformers does."""

import json
import sys
from pathlib import Path

import pytest
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

from parseback import ChatFormat, load
from parseback.chat import RenderError

HELLO = "{{ bos_token }}{{ messages[0].content }}{{ eos_token }}"
SAY_HI = [{"role": "user", "content": "hi"}]


def write(directory, **files):
    """Write each file, turning `_json` and `_jinja` at the end of a name into its extension."""
    directory.mkdir(exist_ok=True)
    for name, value in files.items():
        stem, extension = name.rsplit("_", 1)
        text = value if isinstance(value, str) else json.dumps(value)
        (directory / f"{stem}.{extension}").write_text(text, "utf-8")
    return directory


def test_template_in_the_tokenizer_config(tmp_path):
    write(
        tmp_path,
        tokenizer_config_json={"chat_template": HELLO, "bos_token": "<s>", "eos_token": {"content": "</s>"}},
    )
    assert load(tmp_path).render(SAY_HI) == "<s>hi</s>"


def test_template_file_wins_over_the_config(tmp_path):
    write(tmp_path, tokenizer_config_json={"chat_template": "old"}, chat_template_jinja=HELLO)
    assert load(str(tmp_path)).template == HELLO


def test_template_of_a_processor(tmp_path):
    write(tmp_path, tokenizer_config_json={}, chat_template_json={"chat_template": HELLO})
    assert load(tmp_path).template == HELLO


def test_special_tokens_in_a_file_of_their_own(tmp_path):
    tokens = {"eos_token": {"content": "</s>"}, "additional_special_tokens": ["<x>"]}
    write(tmp_path, tokenizer_config_json={"chat_template": HELLO}, special_tokens_map_json=tokens)
    assert load(tmp_path).special_tokens == {"eos_token": "</s>"}


def test_extra_special_tokens(tmp_path):
    write(
        tmp_path,
        tokenizer_config_json={"chat_template": "x", "extra_special_tokens": {"image_token": "<image>"}},
    )
    assert load(tmp_path).special_tokens == {"image_token": "<image>"}


@pytest.mark.parametrize("name", ["tool_use", "default"])
def test_named_templates(tmp_path, name):
    named = [{"name": "rag", "template": "no"}, {"name": name, "template": HELLO}]
    write(tmp_path, tokenizer_config_json={"chat_template": named})
    assert load(tmp_path).template == HELLO


def test_response_template(tmp_path):
    write(tmp_path, tokenizer_config_json={"chat_template": HELLO, "response_template": {"fields": {}}})
    assert load(tmp_path).response_template == {"fields": {}}


def test_jinja_file(tmp_path):
    write(tmp_path, café_jinja="{{ messages[0].content }} ☕")
    assert load(tmp_path / "café.jinja").render(SAY_HI) == "hi ☕"


def test_chat_format_is_returned_as_it_is():
    chat = ChatFormat("x")
    assert load(chat) is chat


@pytest.mark.parametrize("missing", ["./nowhere", "/nowhere", "~/nowhere", "a/b/c", "nowhere.jinja"])
def test_missing_path(missing):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load(missing)


def test_no_chat_template(tmp_path):
    with pytest.raises(LookupError, match="has no chat template"):
        load(write(tmp_path, tokenizer_config_json={}))


@pytest.mark.parametrize(
    ("files", "complaint"),
    [
        ({"tokenizer_config_json": "{"}, "tokenizer_config.json is not valid JSON"),
        ({"tokenizer_config_json": '{"a":' * 100_000}, "tokenizer_config.json is not valid JSON"),
        ({"tokenizer_config_json": []}, "tokenizer_config.json is not a JSON object"),
        ({"chat_template_json": []}, "chat_template.json is not a JSON object"),
        ({"chat_template_jinja": HELLO, "special_tokens_map_json": []}, "special_tokens_map.json is not a JSON"),
        ({"tokenizer_config_json": {"chat_template": 5}}, "chat template is not text"),
        ({"tokenizer_config_json": {"chat_template": {"default": ["x"]}}}, "chat template is not text"),
    ],
    ids=str,
)
def test_files_that_make_no_sense(tmp_path, files, complaint):
    """They come from strangers, so they get a message and not a traceback."""
    with pytest.raises(ValueError, match=complaint):
        load(write(tmp_path, **files))


@pytest.mark.skipif(sys.platform == "win32", reason="links need special rights on Windows")
@pytest.mark.parametrize("target", ["../credentials.json", ".git/config", "../" + "0a" * 32])
def test_links_to_secrets(tmp_path, target):
    """Git keeps links, so the repository of a stranger can have one to a secret of whoever clones it.

    The address in `.git/config` may have a token, and some programs name their secrets after a hash.
    """
    model = write(tmp_path / "model", chat_template_jinja=HELLO)
    (model / target).parent.mkdir(exist_ok=True)
    (model / target).write_text('{"refresh_token": "hush"}')
    (model / "special_tokens_map.json").symlink_to(target)
    with pytest.raises(ValueError, match=r"special_tokens_map.json is a link to .*" + Path(target).name):
        load(model)


@pytest.mark.skipif(sys.platform == "win32", reason="links need special rights on Windows")
@pytest.mark.parametrize("name", ["0a" * 20, "0a/" + "0a" * 32])
def test_links_of_the_cache(tmp_path, name):
    """In the cache of Hugging Face, files are links to others that are named after their hash."""
    blob, model = tmp_path / "blobs" / name, write(tmp_path / "snapshots")
    blob.parent.mkdir(parents=True)
    blob.write_text(HELLO)
    (model / "chat_template.jinja").symlink_to(blob)
    assert load(model).template == HELLO


@pytest.mark.parametrize("named", [["x"], [{"name": "default"}], {"rag": "x"}])
def test_named_templates_that_do_not_help(tmp_path, named):
    with pytest.raises(LookupError, match="has no chat template"):
        load(write(tmp_path, tokenizer_config_json={"chat_template": named}))


def test_whatever_a_template_raises_is_a_render_error():
    with pytest.raises(RenderError, match="No"):
        ChatFormat("{{ raise_exception('No.') }}").render(SAY_HI)
    with pytest.raises(RenderError):
        ChatFormat("{{ messages[7].content }}").render(SAY_HI)


def test_variables_reach_the_template():
    assert ChatFormat("{{ mood }}{{ eos_token }}").render([], mood="calm", eos_token=".") == "calm."


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """A Hub with one model, which records what is downloaded from it."""
    asked = []

    def download(repo_id, name, revision=None):
        asked.append((repo_id, name, revision))
        if not (tmp_path / name).is_file():
            raise EntryNotFoundError(f"no {name}")
        return str(tmp_path / name)

    monkeypatch.setattr("parseback.chat.hf_hub_download", download)
    write(
        tmp_path,
        tokenizer_config_json={"chat_template": "old", "eos_token": "</s>"},
        chat_template_jinja=HELLO,
    )
    return asked


def test_model_on_the_hub(hub):
    chat = load("some/model", revision="abc123")
    assert (chat.template, chat.special_tokens, chat.name) == (HELLO, {"eos_token": "</s>"}, "some/model")
    assert hub == [("some/model", name, "abc123") for name in ("tokenizer_config.json", "chat_template.jinja")]


@pytest.mark.usefixtures("hub")
def test_files_that_the_hub_does_not_have(tmp_path):
    (tmp_path / "chat_template.jinja").unlink()
    assert load("some/model").template == "old"


def test_no_connection(monkeypatch):
    def download(*_, **__):
        raise LocalEntryNotFoundError("no connection")

    monkeypatch.setattr("parseback.chat.hf_hub_download", download)
    with pytest.raises(OSError, match="no connection"):
        load("some/model")
