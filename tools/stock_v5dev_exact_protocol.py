"""Fail-closed protocol for a warm native-PCM cache benchmark."""
from dataclasses import dataclass
import math
import statistics


WARMUP_SEED = 1889
SEEDS = (2027, 5003, 8699, 13997, 18313, 22531)


class InvalidBenchmark(RuntimeError):
    """Don't publish benchmark timings when a validity check failed."""


@dataclass(frozen=True)
class Render:
    pcm: bytes
    seconds: float
    hits: int


def benchmark(render):
    """Callback receives (seed, cache_enabled); it must snapshot PCM per call."""
    def checked(seed, enabled, *, warming=False):
        r = render(seed, enabled)
        if (not isinstance(r.pcm, bytes) or not r.pcm or len(r.pcm) % 2
                or not math.isfinite(r.seconds) or r.seconds <= 0
                or type(r.hits) is not int or r.hits < 0):
            raise InvalidBenchmark("Invalid native PCM, clock, or hit observation.")
        if not enabled and r.hits:
            raise InvalidBenchmark("Baseline took a cache hit.")
        if enabled and not warming and not r.hits:
            raise InvalidBenchmark("An optimized measured request did not hit the cache.")
        return r

    checked(WARMUP_SEED, False)
    control = checked(WARMUP_SEED, False)
    if checked(WARMUP_SEED, False).pcm != control.pcm:
        raise InvalidBenchmark("Stock repeated PCM differs before timing; parity is inconclusive.")
    checked(WARMUP_SEED, True, warming=True)
    baseline, optimized, hits = [], [], []
    for i, seed in enumerate(SEEDS):
        order = (False, True) if i % 2 == 0 else (True, False)
        out = {mode: checked(seed, mode) for mode in order}
        if out[False].pcm != out[True].pcm:
            if checked(seed, False).pcm != out[False].pcm:
                raise InvalidBenchmark("Stock repeated PCM differs at a failed seed; parity is inconclusive.")
            raise InvalidBenchmark("Native PCM changed at fixed seed; leave optimization disabled.")
        baseline.append(out[False].seconds)
        optimized.append(out[True].seconds)
        hits.append(out[True].hits)
    if checked(WARMUP_SEED, False).pcm != control.pcm:
        raise InvalidBenchmark("Stock PCM changed by the end of timing; parity is inconclusive.")
    paired_ms = [(a-b)*1000 for a, b in zip(baseline, optimized)]
    return dict(identical_pcm_pairs=len(SEEDS), warmed_requests_with_hits=len(hits),
                minimum_optimized_hits=min(hits), baseline_repeat_control=True,
                baseline_median_seconds=statistics.median(baseline),
                optimized_median_seconds=statistics.median(optimized),
                paired_median_savings_ms=statistics.median(paired_ms),
                pairs_faster=sum(ms > 0 for ms in paired_ms))
