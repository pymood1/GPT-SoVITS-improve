"""Bounded exact native PCM, RNG, and hit gate for the T4 CFG reuse candidate."""
from dataclasses import dataclass
import math
from statistics import median

LABELS = ("short", "medium")
SEEDS = (2027, 5003, 8699)
WARM_SEED = 1889
STEPS = 32
PROJECTIONS = 23
HITS_PER_CHUNK = STEPS * PROJECTIONS
MAX_CHUNKS = 8


@dataclass(frozen=True)
class Sample:
    pcm: bytes
    cpu_rng: bytes
    cuda_rng: bytes
    seconds: float
    chunks: int
    hits: int
    matched: int
    misses: int


def check_sample(s, mode):
    if (type(s) is not Sample or type(s.pcm) is not bytes or not s.pcm or len(s.pcm)%2
            or not any(s.pcm)
            or any(type(x) is not bytes or not 0 < len(x) <= 131072 for x in (s.cpu_rng,s.cuda_rng))
            or type(s.seconds) not in (int,float) or not math.isfinite(s.seconds) or not 0 < s.seconds <= 300
            or type(s.chunks) is not int or not 0 < s.chunks <= MAX_CHUNKS
            or any(type(x) is not int or x < 0 for x in (s.hits,s.matched,s.misses))):
        raise ValueError("Invalid CFG comparison sample")
    if mode == "stock":
        if s.hits or s.matched or s.misses:
            raise ValueError("Stock CFG control used reuse")
    elif mode in ("reuse", "audit"):
        if (s.misses or s.matched != STEPS*s.chunks or s.hits != HITS_PER_CHUNK*s.chunks):
            raise ValueError("CFG hit counts did not cover every chunk")
    else:
        raise ValueError("Unknown CFG arm")
    return s


def require_equal(a, b, *, stock=False):
    if a.pcm != b.pcm:
        raise ValueError("Stock repeat changed native PCM" if stock else "CFG candidate changed native PCM")
    if (a.cpu_rng != b.cpu_rng or a.cuda_rng != b.cuda_rng or a.chunks != b.chunks):
        raise ValueError("CFG candidate RNG or chunk count mismatch")


def benchmark_cfg(render):
    """Render callback (label, seed, mode); audit time is never aggregated."""
    out = {}
    for case_index, label in enumerate(LABELS):
        def one(seed, mode):
            return check_sample(render(label,seed,mode),mode)
        warm = one(WARM_SEED,"stock")
        audit = one(WARM_SEED,"audit")
        require_equal(warm,audit)
        beginning = one(SEEDS[0],"stock")
        baseline, optimized, hits = [], [], []
        for index, seed in enumerate(SEEDS):
            order = ("stock","reuse") if (index+case_index)%2==0 else ("reuse","stock")
            pair = {mode:one(seed,mode) for mode in order}
            if index == 0:
                require_equal(beginning,pair["stock"],stock=True)
            require_equal(pair["stock"],pair["reuse"])
            baseline.append(pair["stock"].seconds)
            optimized.append(pair["reuse"].seconds)
            hits.append(pair["reuse"].hits)
        require_equal(beginning,one(SEEDS[0],"stock"),stock=True)
        deltas = [1000*(a-b) for a,b in zip(baseline,optimized)]
        out[label] = dict(audit_exact=True, audit_hits=audit.hits,
                          stock_repeat_exact=True, pcm_exact_pairs=len(SEEDS), rng_exact_pairs=len(SEEDS),
                          min_hits=min(hits), max_hits=max(hits),
                          stock_median_seconds=median(baseline), reuse_median_seconds=median(optimized),
                          paired_savings_ms=median(deltas), min_savings_ms=min(deltas),
                          max_savings_ms=max(deltas), faster_pairs=sum(x>0 for x in deltas))
    return out
