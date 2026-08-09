"""Royal Flush Lab: reproducible federated-learning experiment platform."""

from importlib import metadata

try:
    __version__ = metadata.version("royalflushlab")
except metadata.PackageNotFoundError:  # pragma: no cover - editable/uninstalled edge case
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
