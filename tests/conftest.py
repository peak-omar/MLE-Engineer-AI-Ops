"""
Pytest configuration for the test suite.

The model tests load the dataset with a path relative to the ``tests/``
directory (``../data/data.csv``). The Makefile runs ``pytest`` from the
repository root, so without help that relative path would resolve outside
the repo. This autouse fixture chdirs into ``tests/`` for the duration of
every test, restoring the previous cwd afterwards.
"""

import os
from pathlib import Path

import pytest


TESTS_DIR = Path(__file__).resolve().parent


@pytest.fixture(autouse=True)
def _chdir_into_tests(monkeypatch):
    """Run each test with cwd == tests/ so relative data paths resolve."""
    monkeypatch.chdir(TESTS_DIR)
