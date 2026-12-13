"""Shared pytest configuration.

The `slow` marker tags tests that take more than 30 s.  They are excluded from
the default run so `make verify` stays under its 30-minute budget; run them
with `make test-slow` or `pytest -m slow`.
"""
from __future__ import annotations

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: takes more than 30 s; excluded from the default run")


def pytest_collection_modifyitems(config, items):
    if config.getoption("-m") and "slow" in config.getoption("-m"):
        return
    skip = pytest.mark.skip(reason="slow; run with `make test-slow`")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
