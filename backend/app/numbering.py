"""Spot numbering rule (project.md).

Group stalls into rows by the vertical position of their centers (tolerance =
about half the median stall height), sort rows top to bottom, sort stalls in a
row left to right, then number 1..N. Numbers are per photo.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def assign_spot_order(polygons: Sequence[np.ndarray], tolerance_factor: float = 0.5) -> list[int]:
    """Return the indices of `polygons` in numbering order (first element gets id 1).

    polygons: sequence of (4, 2) arrays in pixel coordinates.
    """
    n = len(polygons)
    if n == 0:
        return []
    pts = np.asarray(polygons, dtype=np.float64).reshape(n, -1, 2)
    centers = pts.mean(axis=1)
    heights = pts[:, :, 1].max(axis=1) - pts[:, :, 1].min(axis=1)
    tol = max(float(np.median(heights)) * tolerance_factor, 1.0)

    # Sweep by center-y; a stall joins the current row while it is within `tol`
    # of that row's mean center-y, otherwise it starts a new row.
    by_y = np.argsort(centers[:, 1], kind="stable")
    rows: list[list[int]] = []
    row_mean = 0.0
    for idx in by_y:
        cy = centers[idx, 1]
        if rows and abs(cy - row_mean) <= tol:
            rows[-1].append(int(idx))
            row_mean = float(centers[rows[-1], 1].mean())
        else:
            rows.append([int(idx)])
            row_mean = float(cy)

    order: list[int] = []
    for row in rows:  # rows are already top to bottom
        order.extend(sorted(row, key=lambda i: (centers[i, 0], centers[i, 1])))
    return order
