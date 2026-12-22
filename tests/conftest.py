"""Keep the tests away from the network, and from the caches and the tokens of this machine."""

import os
import tempfile

_home = tempfile.TemporaryDirectory(prefix="parseback-tests-")


def pytest_configure():
    # This runs before any test imports huggingface_hub, which reads its settings only once.
    for variable in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_CACHE", "HF_TOKEN_PATH"):
        os.environ.pop(variable, None)
    os.environ["HF_HOME"] = _home.name
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"
