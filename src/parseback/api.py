"""The two things parseback does: derive a `response_template`, and check one."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from huggingface_hub import snapshot_download

from .chat import CONFIG, ChatFormat, RenderError, load, own
from .infer import find_dialect, infer
from .layout import Underivable
from .probe import Dialect
from .prove import Outcome, Report, modes, prove

__all__ = ["ChatFormat", "Derivation", "Outcome", "Report", "Underivable", "check", "derive", "load"]

# What a tokenizer needs to load. Python files are copied for the tokenizers that need them, but never run.
TOKENIZER_FILES = [
    "config.json",
    "*token*.json",
    "vocab*",
    "merges.txt",
    "*.model",
    "*.tiktoken",
    "tekken.json",
    "*.jinja",
    "chat_template.json",
    "*.py",
]


@dataclass(frozen=True)
class Derivation:
    """A `response_template` worked out from a chat template, with the proof of what it can read."""

    response_template: dict[str, Any]
    report: Report
    source: Any = field(default=None, repr=False)
    revision: str | None = None

    def save(self, directory: str | os.PathLike[str]) -> Path:
        """Put the template where engines look for it: the `tokenizer_config.json` of `directory`.

        If the directory is new or empty, the tokenizer of the model is copied there first.
        """
        path = Path(directory) / CONFIG
        if not path.is_file():
            _copy_tokenizer(self.source, self.revision, path.parent)
        config = json.loads(own(path).read_text("utf-8"))
        config["response_template"] = self.response_template
        text = json.dumps(config, indent=2, ensure_ascii=False) + "\n"
        # Write a new file and swap it in, so that a crash cannot leave half a file, and a link into the cache of
        # Hugging Face is replaced instead of followed.
        with TemporaryDirectory(dir=path.parent, prefix=".parseback-") as folder:
            new = Path(folder, CONFIG)
            new.write_text(text, "utf-8", newline="\n")
            shutil.copymode(path, new)
            new.replace(path)
        return path


def derive(source: Any, *, revision: str | None = None, **variables: Any) -> Derivation:
    """Work out the `response_template` of a model from its chat template, and prove it.

    `source` is a tokenizer or processor, a model directory, a `.jinja` file, or a model id on the Hub.
    `variables` are passed to the chat template, as in `apply_chat_template`.

    Raises `Underivable` if the chat template writes something that the format cannot express.
    """
    chat = load(source, revision)
    dialect = find_dialect(chat, **variables)
    candidates: list[dict[str, Any]] = []
    refusals: list[ValueError] = []
    for mode in modes(chat, **variables):
        try:
            candidate = infer(chat, dialect, **mode)
        except ValueError as error:
            refusals.append(error)
            continue
        if candidate not in candidates:
            candidates.append(candidate)
    if not candidates:
        known = isinstance(refusals[0], (Underivable, RenderError))
        raise Underivable(str(refusals[0]) if known else "the layout of this template is unknown") from refusals[0]
    # What the template prints with reasoning on may tell more than what it prints with it off, or the other way
    # around, so keep the candidate that reads the most.
    reports = [prove(chat, candidate, dialect or Dialect(), **variables) for candidate in candidates]
    best = min(range(len(candidates)), key=lambda i: len(reports[i].named("fail")))
    return Derivation(candidates[best], reports[best], source, revision)


def check(
    source: Any,
    response_template: Mapping[str, Any] | None = None,
    *,
    revision: str | None = None,
    **variables: Any,
) -> Report:
    """Prove a `response_template`: by default, the one that `source` already has."""
    chat = load(source, revision)
    template = chat.response_template if response_template is None else response_template
    if template is None:
        raise LookupError(f"{chat.name} has no response_template")
    return prove(chat, template, find_dialect(chat, **variables) or Dialect(), **variables)


def _copy_tokenizer(source: Any, revision: str | None, directory: Path) -> None:
    if directory.is_dir() and any(directory.iterdir()):
        # They may be of another model, or scripts that would import the Python files some tokenizers come with.
        raise FileExistsError(f"{directory} has files, but no {CONFIG}: a tokenizer needs a directory of its own")
    if hasattr(source, "save_pretrained"):
        source.save_pretrained(directory)
        return
    if isinstance(source, (str, os.PathLike)) and not Path(source).is_file():
        folder = Path(source)
        if not folder.is_dir():
            # Here a `*` matches slashes too, so without "*/*" it would download folders such as `vocab/`.
            snapshot = snapshot_download(
                str(source), revision=revision, allow_patterns=TOKENIZER_FILES, ignore_patterns="*/*"
            )
            folder = Path(snapshot)
        if (folder / CONFIG).is_file():
            files = [own(file) for pattern in TOKENIZER_FILES for file in folder.glob(pattern) if file.is_file()]
            directory.mkdir(parents=True, exist_ok=True)
            for file in files:
                shutil.copyfile(file, directory / file.name)
            return
    raise FileNotFoundError(f"{directory} has no {CONFIG}, and {source} has no tokenizer to copy there")
