"""Load a chat template and print messages with it exactly as Transformers does."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
from transformers.utils.chat_template_utils import render_jinja_template

Message = dict[str, Any]
CONFIG = "tokenizer_config.json"


class RenderError(ValueError):
    """The chat template raised an error, which is how it refuses a conversation."""


@dataclass(frozen=True)
class ChatFormat:
    """A chat template, the special tokens it may print, and the `response_template` published with it, if any."""

    template: str
    special_tokens: Mapping[str, str] = field(default_factory=dict)
    response_template: Mapping[str, Any] | None = None
    name: str = "chat template"

    def render(
        self,
        messages: Sequence[Message],
        tools: Sequence[Any] | None = None,
        *,
        add_generation_prompt: bool = False,
        **variables: Any,
    ) -> str:
        """Print a conversation. `variables` reach the template, like `enable_thinking=False`."""
        names: dict[str, Any] = {"bos_token": "", "eos_token": "", **self.special_tokens, **variables}
        try:
            rendered, _ = render_jinja_template(
                [list(messages)],
                tools=None if tools is None else list(tools),
                chat_template=self.template,
                add_generation_prompt=add_generation_prompt,
                **names,
            )
        except Exception as error:  # a template can raise anything
            raise RenderError(f"the chat template does not render: {str(error)!r}") from error
        return rendered[0]


def load(source: Any, revision: str | None = None) -> ChatFormat:
    """Read a chat format from a tokenizer or processor, a directory, a `.jinja` file, or a model id on the Hub.

    From the Hub only the small text files that hold the template are downloaded: no weights, and no code.
    """
    if isinstance(source, ChatFormat):
        return source
    if not isinstance(source, (str, os.PathLike)):
        return _from_tokenizer(source)
    path = Path(source)
    if path.is_file():
        return ChatFormat(path.read_text("utf-8"), name=str(source))
    if path.is_dir():
        return _from_files(lambda name: _read(path / name), str(source))
    looks_local = (
        isinstance(source, os.PathLike) or source.startswith((".", "/", "~")) or source.endswith(".jinja")
    )
    if looks_local or source.count("/") > 1:
        raise FileNotFoundError(f"{source} does not exist")
    return _from_files(lambda name: _download(source, name, revision), source)


def _from_tokenizer(tokenizer: Any) -> ChatFormat:
    name = getattr(tokenizer, "name_or_path", "") or type(tokenizer).__name__
    inner = getattr(tokenizer, "tokenizer", tokenizer)  # of a processor
    template = getattr(tokenizer, "chat_template", None) or getattr(inner, "chat_template", None)
    tokens = {key: str(token) for key, token in inner.special_tokens_map.items() if not isinstance(token, list)}
    return ChatFormat(_for_tools(template, name), tokens, getattr(inner, "response_template", None), name)


def _from_files(read: Callable[[str], str | None], name: str) -> ChatFormat:
    def read_object(file: str) -> dict[str, Any]:
        text = read(file) or "{}"
        try:
            value = json.loads(text)
        except (ValueError, RecursionError) as error:
            raise ValueError(f"{file} is not valid JSON: {error}") from error
        if not isinstance(value, dict):
            raise ValueError(f"{file} is not a JSON object")
        return value

    config = read_object(CONFIG)
    template = read("chat_template.jinja") or read_object("chat_template.json").get("chat_template")
    template = _for_tools(template or config.get("chat_template"), name)
    if "eos_token" not in config:
        config = {**read_object("special_tokens_map.json"), **config}
    return ChatFormat(template, _special_tokens(config), config.get("response_template"), name)


def _read(path: Path) -> str | None:
    return own(path).read_text("utf-8") if path.is_file() else None


def own(path: Path) -> Path:
    """`path`, unless it is a link: in the model of a stranger, it could lead to a secret of yours.

    The cache of Hugging Face is made of links, but to files named after a hash of what is in them. To write such a
    link, the stranger would have to know the secret.
    """
    target = path.resolve()
    if path.is_symlink() and not re.fullmatch(r".*/blobs/([0-9a-f]{2}/)?[0-9a-f]{40,64}", target.as_posix()):
        raise ValueError(f"{path} is a link to {target}: if you trust it, put a copy there instead")
    return path


def _download(repo_id: str, name: str, revision: str | None) -> str | None:
    try:
        return Path(hf_hub_download(repo_id, name, revision=revision)).read_text("utf-8")
    except LocalEntryNotFoundError:  # there is no connection, and the file is not in the cache
        if name == CONFIG:
            raise
        return None
    except EntryNotFoundError:
        return None


def _for_tools(template: Any, name: str) -> str:
    """The template that Transformers picks when it is given tools."""
    if isinstance(template, list):
        template = {entry.get("name"): entry.get("template") for entry in template if isinstance(entry, dict)}
    if isinstance(template, dict):
        template = template.get("tool_use") or template.get("default")
    if not template:
        raise LookupError(f"{name} has no chat template")
    if not isinstance(template, str):
        raise ValueError(f"the chat template is not text, but {type(template).__name__}")
    return template


def _special_tokens(config: Mapping[str, Any]) -> dict[str, str]:
    extra = config.get("extra_special_tokens")
    tokens = {}
    for key, value in {**config, **(extra if isinstance(extra, dict) else {})}.items():
        text = value.get("content") if isinstance(value, dict) else value
        if key.endswith("_token") and isinstance(text, str):
            tokens[key] = text
    return tokens
