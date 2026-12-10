"""Shared pytest setup: a private temp root so concurrent or sandboxed runs never share pytest's default folder."""
import os
import tempfile
from pathlib import Path


def pytest_configure(config):
    os.environ.setdefault("PYTEST_DEBUG_TEMPROOT", str(Path(tempfile.gettempdir()) / "opmem-pytest"))
    Path(os.environ["PYTEST_DEBUG_TEMPROOT"]).mkdir(parents=True, exist_ok=True)
