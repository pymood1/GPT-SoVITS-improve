"""Isolated CPython cost of current TTS.run request teardown, not model timing."""
import argparse
import ast
import gc
import json
import statistics
import time
from pathlib import Path
from types import SimpleNamespace


def extract_cleanup(path):
    module = ast.parse(path.read_text())
    cls, = (n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "TTS")
    cleanup, = (n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "empty_cache")
    sap = ast.dump(cleanup)
    if not all(word in sap for word in ("id='gc'", "attr='collect'", "attr='empty_cache'")):
        raise ValueError("Not the expected native cleanup path")
    ns = {"gc": gc}
    exec(compile(ast.Module(body=[cleanup], type_ignores=[]), str(path), "exec"), ns)
    return ns["empty_cache"]


def measure(cleanup, live_count, n):
    engine = SimpleNamespace(configs=SimpleNamespace(device="cpu"))
    live = [[i, None] for i in range(live_count)]
    counters, delta = {x: [] for x in ("forced", "none")}, []
    fixture_pcm = b"\x01\x02" * 48_000  # only verifies protocol, not model parity

    def render(force):
        try:
            yield fixture_pcm
        finally:
            if force:
                cleanup(engine)

    for i in range(n):
        pair = {}
        for mode in (("forced", "none") if i % 2 == 0 else ("none", "forced")):
            gen = render(mode == "forced")
            assert next(gen) == fixture_pcm
            start = time.perf_counter_ns()
            gen.close()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            counters[mode].append(elapsed)
            pair[mode] = elapsed
        delta.append(pair["forced"] - pair["none"])
    assert len(live) == live_count and all(gc.is_tracked(v) for v in live[:16])
    return {
        "additional_live_objects": live_count, "pairs": n,
        "forced_median_ms": statistics.median(counters["forced"]),
        "noop_median_ms": statistics.median(counters["none"]),
        "paired_median_ms": statistics.median(delta),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tts_source", type=Path)
    parser.add_argument("--pairs", type=int, default=40)
    args = parser.parse_args()
    if not 8 <= args.pairs <= 100 or args.pairs % 2:
        parser.error("--pairs must be an even integer between 8 and 100")
    cleanup = extract_cleanup(args.tts_source)
    counts = [0, 10_000, 50_000]
    print(json.dumps({"python": __import__("platform").python_version(),
                      "scoped_to": "native forced collection on CPU; no torch model or CUDA",
                      "cases": [measure(cleanup, m, args.pairs) for m in counts]}, indent=2))


if __name__ == "__main__":
    main()
