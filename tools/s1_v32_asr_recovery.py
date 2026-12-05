"""Pair archived V32 ASR metrics by identity; export aggregate counts only."""
import argparse
import json
import math
from pathlib import Path


def summarize(primary, secondary):
    def index(rows):
        result = {}
        for row in rows:
            if row["label"] != "accepted":
                continue
            key = tuple(row[k] for k in ("reference_index", "text_index"))
            e, n = (row[k] for k in ("char_errors", "char_count"))
            if (any(type(x) is not int or x < 1 for x in key) or key in result
                    or type(e) is not int or e < 0 or type(n) is not int or n < 1):
                raise ValueError("Invalid or duplicate ASR score")
            result[key] = e, n
        return result

    a, b = index(primary), index(secondary)
    if not a or a.keys() != b.keys():
        raise ValueError("Incompatible accepted sample identities")
    overlap = dict(both=0, primary_only=0, secondary_only=0, neither=0)
    mismatches = 0
    for key, (ea, na) in a.items():
        eb, nb = b[key]
        ca, cb = 2 * ea >= na, 2 * eb >= nb
        overlap[{(True, True): "both", (True, False): "primary_only",
                 (False, True): "secondary_only", (False, False): "neither"}[ca, cb]] += 1
        mismatches += na != nb

    def aggregate(data):
        return dict(cases=len(data), cer=sum(e for e, _ in data.values()) / sum(n for _, n in data.values()),
                    catastrophic=sum(2 * e >= n for e, n in data.values()))

    return dict(primary=aggregate(a), secondary=aggregate(b), catastrophic_overlap=overlap,
                denominator_mismatches=mismatches,
                scope="Paired recognizer diagnostic only; no human labels or proof of audio root cause.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    def read(name):
        return json.loads((args.root / name).read_text())
    source, a, b = [read(x) for x in ("s1-next-result.json", "screen-audit-asr.json", "screen-audit-xlsr.json")]
    if a["backend"] != "ct2_cuda_float32" or b["backend"] != "xlsr_cuda_fp32":
        raise ValueError("Unexpected ASR backend")
    if b["revision"] != source["secondary_asr"]["revision"]:
        raise ValueError("Unexpected secondary revision")
    result = summarize(a["scores"], b["scores"])
    for got, expected in ((result["primary"], source["waveform_gate"]),
                          (result["secondary"], source["secondary_asr"]["aggregate"])):
        if (got["cases"] != 64 or expected["cases"] != got["cases"]
                or expected["catastrophic"] != got["catastrophic"]
                or not math.isclose(expected["cer"], got["cer"], rel_tol=1e-12)):
            raise ValueError("Recovered scores disagree with published aggregate")
    formatted = json.dumps(result, indent=2, allow_nan=False)
    (args.root / "v32-asr-overlap.json").write_text(formatted + "\n")
    print(formatted)


if __name__ == "__main__":
    main()
