"""PCM and overhead gates for two small stock v5dev profiling workloads."""
import math
from statistics import median
from time import perf_counter

if __package__:
    from .v50_stock_stage_probe import EXPECTED
else:
    from v50_stock_stage_probe import EXPECTED

LABELS = ("short", "medium")
SEEDS = (2027, 5003)
MAX_OVERHEAD_FRACTION = 0.08
MAX_OVERHEAD_MS_FLOOR = 200.0


def validate_stage_row(row):
    def number(x):
        return type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 300_000
    if (set(row) != {"wall_ms", "cuda_interval_ms", "stages"}
            or not number(row["wall_ms"]) or not number(row["cuda_interval_ms"])
            or not row["wall_ms"] or not row["cuda_interval_ms"]
            or set(row["stages"]) != set(EXPECTED)):
        raise ValueError("Invalid stage row")
    for label, item in row["stages"].items():
        if (set(item) != {"calls", "host_interval_ms", "cuda_interval_ms"}
                or type(item["calls"]) is not int or item["calls"] != EXPECTED[label]
                or not number(item["host_interval_ms"]) or not number(item["cuda_interval_ms"])):
            raise ValueError("Invalid stage measurement")
    return row


def profile_cases(render, *, sync, clock=perf_counter):
    """Callback takes (label, seed, profiled), returns (native PCM bytes, optional trace)."""
    def measure(label, seed, profiled):
        sync()
        start = clock()
        pcm, row = render(label, seed, profiled)
        sync()
        elapsed = (clock()-start)*1000.0
        if not math.isfinite(elapsed) or not 0 < elapsed <= 300_000:
            raise ValueError("Invalid wall-clock duration")
        if not isinstance(pcm, bytes) or not pcm or len(pcm) % 2 or not any(pcm):
            raise ValueError("Invalid native PCM for stage comparison")
        if profiled:
            validate_stage_row(row)
        elif row is not None:
            raise ValueError("Unexpected trace in stock control")
        return pcm, row, elapsed

    result = {}
    for label in LABELS:
        measure(label, 1889, False)
        dts, overhead, rows = [], [], []
        for index, seed in enumerate(SEEDS):
            order = (False, True, False) if index == 0 else (True, False, False)
            values = [measure(label, seed, mode) for mode in order]
            stock = [r for r, mode in zip(values, order) if not mode]
            traced = next(r for r, mode in zip(values, order) if mode)
            if stock[0][0] != stock[1][0]:
                raise ValueError("Stock repeat changed native PCM")
            if stock[0][0] != traced[0]:
                raise ValueError("Profiler changed native PCM")
            base = median(r[2] for r in stock)
            dts.append(base)
            overhead.append(traced[2] - base)
            rows.append(traced[1])
        usable = all(abs(delta) <= max(MAX_OVERHEAD_MS_FLOOR, base * MAX_OVERHEAD_FRACTION)
                     for base, delta in zip(dts, overhead))
        case = {"stock_repeat_exact": len(SEEDS), "profile_pcm_exact": len(SEEDS),
                "stock_wall_ms": median(dts), "profile_delta_ms": median(overhead),
                "max_abs_delta_ms": max(abs(x) for x in overhead),
                "stage_timing_usable": usable}
        if usable:
            case["profile"] = {"wall_ms": median(r["wall_ms"] for r in rows),
                               "cuda_interval_ms": median(r["cuda_interval_ms"] for r in rows),
                               "stages": {key: {"calls": expected,
                                  "host_interval_ms": median(r["stages"][key]["host_interval_ms"] for r in rows),
                                  "cuda_interval_ms": median(r["stages"][key]["cuda_interval_ms"] for r in rows)}
                                  for key, expected in EXPECTED.items()}}
        result[label] = case
    return result
