"""Measure Korean reference-text scoring drift; never print transcripts or IDs."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import unicodedata

import pyarrow.parquet as pq

REV = "987cedce3de1a73ce286789483fa3fb7778e0164"
SOURCE = "TeamUNIVA/ko_asr_benchmarks"
COLUMNS = ["id", "duration", "text_original", "text_tn", "text_itn"]


def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum())


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        n = [i]
        for j, y in enumerate(b, 1):
            n.append(min(n[-1]+1, row[j]+1, row[j-1]+(x != y)))
        row = n
    return row[-1]


def analyze(rows):
    strata = defaultdict(lambda: dict(rows=0, tn_chars=0, original_differs=0, itn_differs=0,
                                      orig_edits=0, itn_edits=0))
    ids = set()
    for r in rows:
        key = r["id"]
        if key in ids or not key.startswith("common_voice_"):
            raise ValueError("Unexpected or duplicate row key")
        ids.add(key)
        tn, itn, orig = (norm(r[k]) for k in ("text_tn", "text_itn", "text_original"))
        dur = float(r["duration"])
        if not tn or not itn or not orig or not 0 < dur < 90:
            raise ValueError("Malformed control row")
        if dur < 3:
            length = "under_3s"
        elif dur < 8:
            length = "3_to_under_8s"
        elif dur <= 18:
            length = "8_to_18s"
        else:
            length = "over_18s"
        for label in ("all", length):
            s = strata[label]
            s["rows"] += 1
            s["tn_chars"] += len(tn)
            s["original_differs"] += orig != tn
            s["itn_differs"] += itn != tn
            s["orig_edits"] += distance(tn, orig)
            s["itn_edits"] += distance(tn, itn)
    for s in strata.values():
        s["orig_vs_tn_cer_pct"] = round(100 * s["orig_edits"] / s["tn_chars"], 4)
        s["itn_vs_tn_cer_pct"] = round(100 * s["itn_edits"] / s["tn_chars"], 4)
    return dict(strata)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquet", type=Path)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    with args.parquet.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != args.sha256:
        p.error("Pinned parquet hash mismatch")
    data = pq.ParquetFile(args.parquet)
    if data.metadata.num_rows != 564:
        p.error("Unexpected Korean control split size")
    report = analyze(data.read(columns=COLUMNS).to_pylist())
    print(json.dumps(dict(source=SOURCE, revision=REV, sha256=digest,
                          scope="Text-only reference drift on real Korean recordings; not ASR accuracy",
                          speaker_control=False, strata=report), indent=2))


if __name__ == "__main__":
    main()
