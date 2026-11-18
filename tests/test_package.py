"""Smoke test: the package imports and reports its version."""

import iotdrift


def test_version() -> None:
    assert iotdrift.__version__ == "0.1.0"
