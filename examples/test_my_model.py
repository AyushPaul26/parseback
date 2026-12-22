"""Keep the chat template and the response_template of a model in step, as a test in the repository of the model.

    MODEL=./my-model uv run pytest examples/test_my_model.py

Without MODEL, it checks one that is on the Hub.
"""

import os

import parseback


def test_replies_are_read_back():
    report = parseback.check(os.environ.get("MODEL", "Qwen/Qwen3.6-27B"))
    assert report.ok, f"\n{report}"
