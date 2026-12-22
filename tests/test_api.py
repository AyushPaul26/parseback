"""What people do with a derivation: save it, load the tokenizer again, and parse with it."""

import json
import sys

import pytest
from huggingface_hub.utils import filter_repo_objects
from support import FORMATS
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoTokenizer, PreTrainedTokenizerFast

import parseback
from parseback import ChatFormat, check, derive

CONFIG = "tokenizer_config.json"


@pytest.fixture
def tokenizer():
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "<|im_end|>": 1}, "<unk>")),
        unk_token="<unk>",
        eos_token="<|im_end|>",
    )
    tokenizer.chat_template = (FORMATS / "json_tags.jinja").read_text("utf-8")
    return tokenizer


def test_saved_tokenizer_parses_replies(tokenizer, tmp_path):
    derivation = derive(tokenizer)
    assert derivation.report.ok
    assert derivation.save(tmp_path / "new") == tmp_path / "new" / CONFIG

    loaded = AutoTokenizer.from_pretrained(tmp_path / "new")
    assert loaded.response_template == derivation.response_template
    assert check(loaded).ok
    messages = [{"role": "user", "content": "Is it raining in Oslo?"}]
    prompt = loaded.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    call = '{"name": "rain", "arguments": {"city": "Oslo"}}'
    reply = f"<think>\nI should look.\n</think>\n\n<tool_call>\n{call}\n</tool_call><|im_end|>"
    assert loaded.parse_response(reply, prefix=prompt) == {
        "role": "assistant",
        "reasoning_content": "I should look.",
        "tool_calls": [{"type": "function", "function": {"name": "rain", "arguments": {"city": "Oslo"}}}],
    }


def test_save_keeps_the_rest_of_the_config(tmp_path):
    (tmp_path / CONFIG).write_text(json.dumps({"greeting": "olá", "response_template": "old"}), "utf-8")
    derivation = derive(FORMATS / "json_tags.jinja")
    derivation.save(tmp_path)
    config = json.loads((tmp_path / CONFIG).read_text("utf-8"))
    assert config == {"greeting": "olá", "response_template": derivation.response_template}
    assert [file.name for file in tmp_path.iterdir()] == [CONFIG]


@pytest.mark.skipif(sys.platform == "win32", reason="links need special rights on Windows")
def test_save_does_not_write_through_links(tmp_path):
    """In the Hugging Face cache, files are links to blobs that other revisions share."""
    blob, model = tmp_path / "blobs" / ("0a" * 20), tmp_path / "model"
    blob.parent.mkdir()
    blob.write_text("{}")
    blob.chmod(0o640)
    model.mkdir()
    (model / CONFIG).symlink_to(blob)
    derive(FORMATS / "json_tags.jinja").save(model)
    assert blob.read_text() == "{}"
    assert "response_template" in (model / CONFIG).read_text("utf-8")
    assert not (model / CONFIG).is_symlink()
    assert (model / CONFIG).stat().st_mode & 0o777 == 0o640
    assert [file.name for file in model.iterdir()] == [CONFIG]


@pytest.mark.skipif(sys.platform == "win32", reason="links need special rights on Windows")
def test_save_cannot_be_led_to_another_file(tmp_path):
    """A model from a stranger may come with links that point to files of the user."""
    precious, model = tmp_path / "precious", tmp_path / "model"
    precious.write_text("mine")
    model.mkdir()
    (model / CONFIG).write_text("{}")
    (model / f"{CONFIG}.partial").symlink_to(precious)
    derive(FORMATS / "json_tags.jinja").save(model)
    assert precious.read_text() == "mine"


def test_save_copies_the_tokenizer_but_not_the_weights(tokenizer, tmp_path):
    model, new = tmp_path / "model", tmp_path / "new"
    tokenizer.save_pretrained(model)
    (model / "model.safetensors").write_bytes(b"heavy")
    derive(model).save(new)
    assert "response_template" not in (model / CONFIG).read_text("utf-8")
    assert {file.name for file in new.iterdir()} == {file.name for file in model.iterdir()} - {"model.safetensors"}


@pytest.mark.parametrize("copied", [True, False])
def test_save_does_not_mix_a_tokenizer_with_other_files(tokenizer, tmp_path, copied):
    """They may be of another model, or scripts that would import a `json.py` that a stranger put in theirs."""
    model, scripts = tmp_path / "model", tmp_path / "scripts"
    tokenizer.save_pretrained(model)
    scripts.mkdir()
    (scripts / "work.py").write_text("import json")
    with pytest.raises(FileExistsError, match=r"scripts has files, but no tokenizer_config.json"):
        derive(model if copied else tokenizer).save(scripts)
    assert [file.name for file in scripts.iterdir()] == ["work.py"]


def test_save_to_an_empty_directory(tokenizer, tmp_path):
    model, empty = tmp_path / "model", tmp_path / "empty"
    tokenizer.save_pretrained(model)
    (model / "vocabulary").mkdir()  # not a file, although its name looks like one of the tokenizer
    empty.mkdir()
    derivation = derive(model)
    derivation.save(empty)
    assert AutoTokenizer.from_pretrained(empty).response_template == derivation.response_template


@pytest.mark.skipif(sys.platform == "win32", reason="links need special rights on Windows")
def test_save_does_not_copy_what_links_lead_to(tokenizer, tmp_path):
    """Whoever publishes the new directory would publish the secret with it."""
    secret, model, new = tmp_path / "id_ed25519", tmp_path / "model", tmp_path / "new"
    tokenizer.save_pretrained(model)
    secret.write_text("hush")
    (model / "vocab.txt").symlink_to(secret)
    with pytest.raises(ValueError, match=r"vocab.txt is a link to .*id_ed25519"):
        derive(model).save(new)
    assert not new.exists()
    new.mkdir()
    (new / CONFIG).symlink_to(secret)
    with pytest.raises(ValueError, match=r"is a link to .*id_ed25519"):
        derive(FORMATS / "json_tags.jinja").save(new)


def test_save_downloads_only_the_tokenizer(tokenizer, tmp_path, monkeypatch):
    tokenizer.save_pretrained(tmp_path / "hub")
    asked = {}

    def snapshot(repo_id, **options):
        asked.update(options, repo_id=repo_id)
        return str(tmp_path / "hub")

    def download(_repo_id, name, **_):
        return str(tmp_path / "hub" / name)

    monkeypatch.setattr("parseback.api.snapshot_download", snapshot)
    monkeypatch.setattr("parseback.chat.hf_hub_download", download)
    derive("some/model", revision="abc123").save(tmp_path / "new")
    assert (asked["repo_id"], asked["revision"]) == ("some/model", "abc123")
    files = ["tokenizer.json", "vocab.txt", "model.safetensors", "vocab/model.safetensors", "code/tokenizer.py"]
    wanted = filter_repo_objects(
        files, allow_patterns=asked["allow_patterns"], ignore_patterns=asked["ignore_patterns"]
    )
    assert list(wanted) == ["tokenizer.json", "vocab.txt"]


@pytest.mark.parametrize(
    "source", [FORMATS / "json_tags.jinja", ChatFormat((FORMATS / "json_tags.jinja").read_text("utf-8"))]
)
def test_nowhere_to_save(source, tmp_path):
    with pytest.raises(FileNotFoundError, match="no tokenizer to copy"):
        derive(source).save(tmp_path / "new")


def test_unknown_names():
    with pytest.raises(AttributeError, match="no attribute 'parse'"):
        parseback.parse  # noqa: B018
