"""Cut rendered text at marks and tags."""

from __future__ import annotations

import re
from collections.abc import Iterable

TAG = re.compile(r"<[^<>\s][^<>\n]*>|\[/?[A-Z][A-Z_ ]*\]")
_TOKEN = re.compile(TAG.pattern + r"|\s+|\w+|.", re.DOTALL)

# While text streams in, the parser holds back what may still become a delimiter, and searches it again for each
# new token. So that a model that repeats itself cannot make it hold everything, all that repeats in the regex of
# a delimiter has a limit.
SPACE = r"\s{0,64}"


def tokens(text: str) -> list[str]:
    """Tags, words, runs of whitespace and single symbols. Joined, they give `text` back."""
    return _TOKEN.findall(text)


def shared_start(a: str, b: str, *, loose: bool = False) -> tuple[int, int]:
    """Where `a` and `b` stop being equal, as an offset into each, without ever splitting a tag.

    With `loose`, whitespace that only one of them has is skipped.
    """
    left, right, i, j = tokens(a), tokens(b), 0, 0
    while i < len(left) and j < len(right):
        if left[i] == right[j]:
            i, j = i + 1, j + 1
        elif loose and left[i].isspace():
            i += 1
        elif loose and right[j].isspace():
            j += 1
        else:
            break
    return len("".join(left[:i])), len("".join(right[:j]))


def common_start(a: str, b: str, *, loose: bool = False) -> str:
    return a[: shared_start(a, b, loose=loose)[0]]


def common_end(a: str, b: str) -> str:
    shared = []
    for left, right in zip(reversed(tokens(a)), reversed(tokens(b)), strict=False):
        if left != right:
            break
        shared.append(left)
    return "".join(reversed(shared))


def before(text: str, mark: str) -> str:
    """What comes before the first `mark`."""
    return text[: text.index(mark)]


def after(text: str, mark: str) -> str:
    """What comes after the last `mark`."""
    return text[text.rindex(mark) + len(mark) :]


def between(text: str, start: str, end: str) -> str:
    return before(text[text.index(start) + len(start) :], end)


def cut(text: str, marks: Iterable[str]) -> str:
    """`text` up to the first of the `marks` that it contains."""
    return text[: min((text.index(mark) for mark in marks if mark in text), default=len(text))]


def last_tag(text: str) -> str:
    """From the last tag of `text` to its end, or all of it if it has no tags."""
    text = text.strip()
    tags = list(TAG.finditer(text))
    return text[tags[-1].start() :] if tags else text


def counterpart(text: str) -> str:
    """What closes the tag that `text` ends with, as `</think>` does with `<think>`, or "" if it opens none."""
    tag = re.search(r"([<\[])([\w:.-]+[>\]])\s*$", text)
    return f"{tag[1]}/{tag[2]}" if tag else ""


def delimiters(text: str) -> list[str]:
    """The tags of `text` one by one, or the whole text if there is more to it than tags."""
    tags = TAG.findall(text)
    return tags if "".join(tags) == "".join(text.split()) else [text.strip()]


def unique(items: Iterable[str]) -> list[str]:
    """`items` in order, without repetitions or empty strings."""
    return [item for item in dict.fromkeys(items) if item]


def one_or_many(values: list[str]) -> str | list[str]:
    return values[0] if len(values) == 1 else values


def escape(text: str) -> str:
    """`re.escape`, but leaving spaces readable."""
    return re.escape(text).replace("\\ ", " ")


def pattern(text: str) -> str:
    """A regex for `text` that accepts any whitespace where it breaks a line."""
    return "".join(SPACE if "\n" in part else escape(part) for part in re.split(r"(\s*\n\s*)", text))


def stop(following: str) -> str:
    """The symbol that ends a name before `following`, escaped, or "" if names can have it too."""
    symbol = following.lstrip()[:1]
    return "" if re.match(r"[\w./-]", symbol) else re.escape(symbol)


def word(following: str) -> str:
    """A regex for a name or an id that ends where `following` starts. MCP allows names of 128 characters."""
    symbol = stop(following)
    return (rf"[^\s{symbol}]" if symbol else r"\S") + "{1,256}"
