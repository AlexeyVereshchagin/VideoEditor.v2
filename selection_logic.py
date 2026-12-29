"""Pure helpers for mouse-based fragment selection.

This module deliberately has no Qt dependency so selection boundary rules can
be unit-tested independently of the desktop interface.
"""
from __future__ import annotations


def constrain_selection_endpoint(
    start_ms: float,
    target_ms: float,
    markers_ms: list[float] | tuple[float, ...],
    deduplicate_ms: float = 20.0,
) -> float:
    """Return the first marker crossed from ``start_ms`` toward ``target_ms``.

    If no marker is crossed, return the requested endpoint unchanged.  The
    small deduplication margin avoids treating a marker at the starting point
    as a marker crossed by the drag.
    """
    start = float(start_ms)
    target = float(target_ms)
    gap = max(0.0, float(deduplicate_ms))
    markers = sorted(float(m) for m in markers_ms)
    if target > start:
        crossed = [m for m in markers if start + gap < m <= target + 1e-6]
        if crossed:
            return crossed[0]
    elif target < start:
        crossed = [m for m in markers if target - 1e-6 <= m < start - gap]
        if crossed:
            return crossed[-1]
    return target


def snap_fragment_boundaries(
    start_ms: float,
    end_ms: float,
    existing_markers_ms: list[float] | tuple[float, ...],
    deduplicate_ms: float = 20.0,
    min_gap_ms: float = 5.0,
) -> tuple[float, float, list[float], list[float]] | None:
    """Snap selection ends to nearby marks and return the updated mark list.

    Result: ``(left, right, all_markers, newly_added_markers)``.  ``None`` is
    returned when snapping collapses the interval below the allowed minimum.
    """
    a, b = sorted((float(start_ms), float(end_ms)))
    old = sorted(set(round(float(m), 3) for m in existing_markers_ms))
    markers = list(old)
    dedup = max(0.0, float(deduplicate_ms))
    min_gap = max(0.0, float(min_gap_ms))
    added: list[float] = []
    snapped: list[float] = []

    for boundary in (a, b):
        nearby = [m for m in markers if abs(m - boundary) < dedup]
        if nearby:
            snapped.append(min(nearby, key=lambda m: abs(m - boundary)))
            continue
        too_close = [m for m in markers if abs(m - boundary) < min_gap]
        if too_close:
            snapped.append(min(too_close, key=lambda m: abs(m - boundary)))
            continue
        point = round(boundary, 3)
        markers.append(point)
        added.append(point)
        snapped.append(point)

    left, right = sorted(snapped)
    minimum = max(dedup, min_gap)
    if right - left < minimum:
        return None
    all_markers = sorted(set(round(float(m), 3) for m in markers))
    return float(left), float(right), all_markers, added
