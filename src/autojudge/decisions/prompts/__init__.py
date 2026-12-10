"""Loader for Markdown prompt templates in autojudge.decisions."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from string import Template
from typing import Any

_PROMPTS_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def _read_template(filename: str) -> str:
    return (_PROMPTS_DIR / filename).read_text(encoding="utf-8").rstrip("\r\n")


def load_prompt(filename: str, **params: Any) -> str:
    """Load a Markdown prompt template and substitute `$key` placeholders."""
    text = _read_template(filename)
    if not params:
        return text
    return Template(text).substitute(**params)
