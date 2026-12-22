"""Keep the table of docs/models.md: what parseback reads of real models, at the revisions that the table links to.

    uv run benchmarks/models.py                # check the table against what parseback does now
    uv run benchmarks/models.py --latest       # check the newest revision of every model instead
    uv run benchmarks/models.py org/model ...  # add these models, or move them to their newest revision

Rows that turn out different are rewritten, and then the exit code is 1. Only chat templates are downloaded.
"""

from __future__ import annotations

import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi

from parseback import Report, Underivable, check, derive, load

TABLE = Path(__file__).parents[1] / "docs" / "models.md"
ROW = re.compile(r"^\| \[.+?\]\(https://huggingface\.co/([^/]+/[^/]+)/tree/(\w+)\) \|.*\n", re.MULTILINE)


def summary(report: Report) -> str:
    counts = {"passed": "pass", "ambiguous": "ambiguous", "failed": "fail", "skipped": "skip"}
    text = ", ".join(
        f"{len(report.named(status))} {word}" for word, status in counts.items() if report.named(status)
    )
    details = [f"{one.status}: {one.probe}" for one in report.outcomes if one.status in {"ambiguous", "fail"}]
    more = [f"and {len(details) - 4} more"] if len(details) > 5 else []
    return "<br>".join([text, *details[: 4 if more else 5], *more])


def result(model: str, revision: str) -> str:
    """The cells of a model after its name."""
    chat = load(model, revision)
    try:
        derivation = derive(chat)
    except Underivable as error:
        derived = f"not supported: {error}"
    else:
        derived = summary(derivation.report)
        if "tool_calls" not in derivation.response_template["fields"]:
            derived += "<br>the chat template does not print tool calls"
    return f"{derived} | {summary(check(chat)) if chat.response_template else 'none'}"


def main() -> int:
    text = TABLE.read_text("utf-8")
    before = {match[1]: (match[2], match[0]) for match in ROW.finditer(text)}
    named = [argument for argument in sys.argv[1:] if not argument.startswith("-")]

    def row(model: str) -> str:
        newest = named or "--latest" in sys.argv
        revision = HfApi().model_info(model).sha if newest else before[model][0]
        cells = result(model, revision)
        if model in before and before[model][1].endswith(f") | {cells} |\n"):
            return before[model][1]
        return f"| [{model}](https://huggingface.co/{model}/tree/{revision}) | {cells} |\n"

    models = named or list(before)
    rows = {model: line for model, (_, line) in before.items()}
    with ThreadPoolExecutor(8) as threads:
        rows.update(zip(models, threads.map(row, models), strict=True))
    changed = [line for model, line in rows.items() if line != before.get(model, ("", ""))[1]]
    head = ROW.sub("", text).rstrip("\n")
    TABLE.write_text("\n".join([head, "".join(rows[model] for model in sorted(rows, key=str.lower))]), "utf-8")
    print(*changed or ["Nothing changed.\n"], sep="", end="")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
