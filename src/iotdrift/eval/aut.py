"""Area Under the (F1-vs-horizon) curve, AUT.

Task I scores a model at four test periods that are not equally spaced in time
(+1, +2 and +4 months and the latest week).  Two summaries are reported:

* **AUT (equal spacing)** is the TESSERACT definition for a curve sampled at
  equally spaced test periods.  With ``N`` points it is the mean of the ``N-1``
  trapezoid mid-heights: ``AUT = 1/(N-1) * sum_k (f_k + f_{k+1}) / 2``.  It is
  what TESSERACT reports and only needs the F1 values.
* **AUT (time)** uses the real distances between the periods on the x-axis
  (days after the end of training): the trapezoidal area under the curve
  divided by ``x_N - x_1``.  It is the mean F1 weighted by how much time each
  pair of periods covers, so a long gap between two periods counts more.

Both reduce to the single F1 when there is only one period.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def aut(f1_values: Sequence[float], x_positions: Sequence[float] | None = None) -> float:
    """Return the area under the F1-vs-horizon curve, normalised to a mean F1.

    ``f1_values`` are the scores in horizon order.  With ``x_positions`` left
    as ``None`` the periods are treated as equally spaced and the TESSERACT
    formula is used.  With ``x_positions`` the trapezoidal area is divided by
    the total x span.  A single value is returned unchanged.
    """
    values = np.asarray(f1_values, dtype=float)
    if values.size == 0:
        raise ValueError("aut needs at least one F1 value")
    if values.size == 1:
        return float(values[0])

    if x_positions is None:
        # Equal spacing: the mean of the trapezoid mid-heights.
        return float(np.mean((values[:-1] + values[1:]) / 2.0))

    positions = np.asarray(x_positions, dtype=float)
    if positions.size != values.size:
        raise ValueError("x_positions and f1_values must have the same length")
    span = float(positions[-1] - positions[0])
    if span == 0.0:
        raise ValueError("x_positions must span a non-zero range")
    area = float(np.trapezoid(values, positions))
    return area / span
