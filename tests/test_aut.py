"""Tests for the AUT summaries (Task I)."""

from __future__ import annotations

import pytest

from iotdrift.eval.aut import aut


def test_single_value_is_returned_unchanged() -> None:
    """One test period has no area; its F1 is the AUT."""
    assert aut([0.7]) == pytest.approx(0.7)


def test_constant_curve_gives_that_constant() -> None:
    """A flat curve integrates to its own value, equal or unequal spacing."""
    assert aut([0.4, 0.4, 0.4, 0.4]) == pytest.approx(0.4)
    assert aut([0.4, 0.4, 0.4, 0.4], [34, 63, 122, 138]) == pytest.approx(0.4)


def test_linear_one_to_zero_is_half() -> None:
    """A line sampled evenly from 1 down to 0 averages to 0.5."""
    assert aut([1.0, 2 / 3, 1 / 3, 0.0]) == pytest.approx(0.5)


def test_linear_in_time_is_half() -> None:
    """A line that is straight in x still averages to 0.5 over the x span."""
    assert aut([1.0, 0.75, 0.25, 0.0], [0, 1, 3, 4]) == pytest.approx(0.5)


def test_equal_spacing_matches_tesseract_hand_example() -> None:
    """Equal x positions reproduce the TESSERACT mid-height formula."""
    values = [0.9, 0.6, 0.3, 0.3]
    expected = ((0.9 + 0.6) / 2 + (0.6 + 0.3) / 2 + (0.3 + 0.3) / 2) / 3
    assert aut(values) == pytest.approx(expected)
    assert aut(values, [0, 1, 2, 3]) == pytest.approx(expected)


def test_unequal_x_hand_example() -> None:
    """Three points at x = 0, 1, 3: area 1.5 over a span of 3 gives 0.5."""
    assert aut([0.0, 1.0, 0.0], [0, 1, 3]) == pytest.approx(0.5)


def test_empty_input_raises() -> None:
    """An AUT needs at least one value."""
    with pytest.raises(ValueError):
        aut([])


def test_length_mismatch_raises() -> None:
    """x_positions must have the same length as the F1 values."""
    with pytest.raises(ValueError):
        aut([0.1, 0.2], [1, 2, 3])


def test_zero_x_span_raises() -> None:
    """A zero-length x range cannot be normalised."""
    with pytest.raises(ValueError):
        aut([0.1, 0.2], [5, 5])
