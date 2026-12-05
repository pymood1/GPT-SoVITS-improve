"""Research-only paired pitch summary using unique monotonic DTW anchors."""
import math
from collections import Counter

import numpy as np

from tools.s1_pitch_guard import window_median

WINDOW_NAMES = ("before", "dip", "after")


def _unique_anchors(path, start, stop, last_y, cost_ceiling):
    chosen = []
    last_x = start - 1
    for x, y, cost in path:
        if start <= x < stop and x > last_x and y > last_y and cost <= cost_ceiling:
            chosen.append((x, y))
            last_x, last_y = x, y
    return chosen, last_y


def summarize_pair(candidate, control, path, windows, *, max_cost=.28):
    """Consume chronological unit-step (x, y, finite cost) DTW triples.

    Each input frame is counted at most once across all windows. Both medians
    use the same jointly voiced anchors. This does not independently certify
    the aligner, and the ratio/cost defaults are provisional, for V48-style
    normalized MFCC distance. No alignment output is treated as naturalness.
    """
    if not math.isfinite(max_cost) or max_cost < 0:
        raise ValueError("invalid cost limit")
    if set(windows) != set(WINDOW_NAMES):
        raise ValueError("need before, dip, and after windows")
    previous_stop = 0
    for name in WINDOW_NAMES:
        start, stop = windows[name]
        if not (previous_stop <= start < stop <= len(candidate) and stop - start >= 5):
            raise ValueError("require ordered, disjoint windows of at least five centers")
        previous_stop = stop

    path = tuple(path)
    previous = None
    for x, y, cost in path:
        if not (0 <= x < len(candidate) and 0 <= y < len(control)
                and isinstance(x, (int, np.integer)) and isinstance(y, (int, np.integer))
                and math.isfinite(cost) and cost >= 0):
            raise ValueError("invalid DTW anchor")
        if previous is not None and (x - previous[0], y - previous[1]) not in {
                (0, 1), (1, 0), (1, 1)}:
            raise ValueError("DTW path must be forward with unit steps")
        previous = x, y

    reports = {}
    last_y = -1
    for name in WINDOW_NAMES:
        start, stop = windows[name]
        anchors, last_y = _unique_anchors(path, start, stop, last_y, max_cost)
        left = [candidate[x] for x, _ in anchors]
        right = [control[y] for _, y in anchors]
        left_counts = dict(Counter(r.status for r in left))
        right_counts = dict(Counter(r.status for r in right))
        both = [(a, b) for a, b in zip(left, right)
                if a.status == b.status == "voiced"]
        expected = stop - start
        status = "supported"
        if len(anchors) < 5 or len(anchors) * 5 < expected * 4:
            status = "weak_alignment"
        elif left_counts.get("octave_ambiguous") or right_counts.get("octave_ambiguous"):
            status = "octave_ambiguous"
        elif len(both) < 5 or len(both) * 5 < expected * 4:
            status = "weak_joint_voicing"
        entry = dict(expected_centers=expected, unique_anchors=len(anchors),
                     jointly_voiced=len(both), candidate_frames=left_counts,
                     control_frames=right_counts, status=status)
        if status == "supported":
            entry["candidate_hz"] = window_median(a for a, _ in both)
            entry["control_hz"] = window_median(b for _, b in both)
        reports[name] = entry
    out = dict(windows=reports, status="inconclusive")
    if all(r["status"] == "supported" for r in reports.values()):
        left_shift = 12 * math.log2(reports["dip"]["candidate_hz"] / reports["before"]["candidate_hz"])
        right_shift = 12 * math.log2(reports["dip"]["control_hz"] / reports["before"]["control_hz"])
        out.update(status="supported", candidate_dip_semitones=left_shift,
                   control_dip_semitones=right_shift,
                   excess_dip_semitones=left_shift - right_shift)
    return out
