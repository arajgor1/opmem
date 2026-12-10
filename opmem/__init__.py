"""opmem: origin-paged long-term memory in one local SQLite file. See `Memory`."""
import os

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")      # ONNX Runtime telemetry is on by default; set before any import

from .memory import MissingApiKeyError, Memory, ModelRequiredError, OpmemError

__version__ = "0.1.0a2"
__all__ = ["Memory", "OpmemError", "ModelRequiredError", "MissingApiKeyError", "__version__"]
