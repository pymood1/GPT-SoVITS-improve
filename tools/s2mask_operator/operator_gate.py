"""Evidence gate for compact-mask operator triage, not an end-to-end decision."""
import math
import statistics

FIXTURES = ((431, 0, 2027), (687, 0, 5003), (687, 17, 2027))
PAIR_COUNT = 20

def decide(rows):
    if tuple((r["frames"], r["padding"], r["seed"]) for r in rows) != FIXTURES:
        raise ValueError("missing or unexpected operator fixtures")
    if any(r.get(k) is not True for r in rows
           for k in ("exact", "repeat_exact", "rng_unchanged", "finite")):
        return {"decision": "reject_parity", "advance": False}
    evaluated = []
    for r in rows:
        timed = r["paired_ms"]
        if len(timed) != PAIR_COUNT or any(
            set(p) != {"stock", "compact", "first"}
            or p["first"] != ("stock" if i % 2 == 0 else "compact")
            or any(type(p[k]) not in (int,float) or not math.isfinite(p[k]) or p[k] <= 0
                   for k in ("stock","compact"))
            for i,p in enumerate(timed)
        ):
            raise ValueError("incomplete or invalid timing pairs")
        peak = r["incremental_peak_bytes"]
        if set(peak) != {"stock","compact"} or any(type(x) is not int or x <= 0 for x in peak.values()):
            raise ValueError("invalid allocator measurement")
        trace = r["dispatch"]
        if set(trace) != {"stock","compact"} or any(
            not v.get("sdpa_backend") or not v.get("cuda_kernels") for v in trace.values()
        ):
            raise ValueError("missing backend or device-kernel evidence")
        delta = [p["stock"] - p["compact"] for p in timed]
        median_stock = statistics.median([p["stock"] for p in timed])
        gain = statistics.median(delta)
        drop = peak["stock"] - peak["compact"]
        evaluated.append(dict(frames=r["frames"], padding=r["padding"], peak_drop_bytes=drop,
          median_stock_ms=median_stock, paired_gain_ms=gain,
          faster_pairs=sum(x > 0 for x in delta),
          memory_signal=drop >= 4 * 2**20 and drop >= .10 * peak["stock"],
          speed_signal=gain >= max(.02, .05 * median_stock) and sum(x>0 for x in delta)>=16,
          latency_regression=gain < -max(.02,.03 * median_stock)))
    # A single flattering case cannot pass; the padded control must pass too.
    memory = all(x["memory_signal"] and not x["latency_regression"] for x in evaluated[1:]) and (
        evaluated[0]["peak_drop_bytes"] >= 0 and not evaluated[0]["latency_regression"])
    speed = all(x["speed_signal"] for x in evaluated)
    return {"decision": "native_pcm_trial" if memory or speed else "no_consistent_operator_benefit",
            "advance": memory or speed, "memory_signal": memory, "speed_signal": speed,
            "rows": evaluated}
