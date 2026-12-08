"""Stable artifact paths, independent of the experiment module layout."""

from pathlib import Path

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = EXPERIMENTS_DIR.parents[1]
