"""Sphinx configuration for Royal Flush Lab."""

from __future__ import annotations

from importlib import metadata

project = "Royal Flush Lab"
copyright = "2026, Royal Flush Lab contributors"
author = "Royal Flush Lab contributors"

try:
    release = metadata.version("royalflushlab")
except metadata.PackageNotFoundError:
    release = "0.0.0"
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

templates_path: list[str] = []
exclude_patterns: list[str] = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "sphinx_rtd_theme"
html_static_path: list[str] = []

nitpicky = False
