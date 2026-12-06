"""Header-only inventory of Zeroth Korean pinned test, never exports clips or speaker IDs."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
from itertools import combinations
import json
from pathlib import Path
import unicodedata

REV = "1fe937899f828af822293d05e086200946088bdf"


def text_key(value):
    return "".join(c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum())


def read_inventory(path):
    import pyarrow.parquet as pq
    import soundfile as sf

    tab = pq.ParquetFile(path)
    groups = defaultdict(list)
    reason = Counter()
    ids = set()
    for batch in tab.iter_batches(batch_size=12, columns=["id", "speaker_id", "text", "audio"]):
        for row in batch.to_pylist():
            key = str(row["id"])
            if key in ids:
                raise ValueError("Duplicate source row ID")
            ids.add(key)
            wav = row["audio"]["bytes"]
            t = text_key(row["text"])
            if not wav or not t:
                reason["missing_audio_or_text"] += 1
                continue
            h = sf.info(io.BytesIO(wav))
            if h.samplerate != 16000 or h.channels != 1:
                reason["not_mono_16k"] += 1
                continue
            seconds = h.frames/h.samplerate
            roles = set()
            if 3 <= seconds <= 10 and len(t) >= 20:
                roles.add("reference")
            if 3 <= seconds <= 8 and len(t) <= 35:
                roles.add("short_target")
            if 8 <= seconds <= 18 and len(t) >= 50:
                roles.add("long_target")
            groups[str(row["speaker_id"])].append((key, t, hashlib.sha256(wav).hexdigest(), roles))
    return groups, reason, len(ids)


def select(groups, blocked_speakers=frozenset(), blocked_text=frozenset()):
    # Inventory only. Apart from blocking known speakers/text, this ensures
    # one distinct reference+short+long bundle per speaker, never cross-role
    # duplicate transcripts or source audio. No quality scores are read.
    text_seen, digest_seen = set(blocked_text), set()
    plans = 0
    pools = Counter()
    for speaker in sorted(groups):
        if speaker in blocked_speakers:
            continue
        kept = [row for row in sorted(groups[speaker]) if row[1] not in text_seen and row[2] not in digest_seen]
        r = {role: [x for x in kept if role in x[3]]
             for role in ("reference", "short_target", "long_target")}
        pools.update(k for k, x in r.items() if x)
        found = None
        for a in r["reference"]:
            for b in r["short_target"]:
                if a[1] == b[1] or a[2] == b[2]:
                    continue
                for c in r["long_target"]:
                    if len({a[1],b[1],c[1]}) == 3 and len({a[2],b[2],c[2]}) == 3:
                        found = (a,b,c)
                        break
                if found:
                    break
            if found:
                break
        if found:
            plans += 1
            text_seen.update(row[1] for row in found)
            digest_seen.update(row[2] for row in found)
    return plans, dict(pools)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("test_parquet", type=Path)
    p.add_argument("--prior-manifest", type=Path, action="append", default=[])
    p.add_argument("--expect-sha256", required=True)
    args = p.parse_args()
    with args.test_parquet.open("rb") as src:
        h = hashlib.file_digest(src, "sha256").hexdigest()
    if h != args.expect_sha256:
        p.error("Unexpected parquet digest")
    blocked, prior_text, checked = set(), set(), 0
    for file in args.prior_manifest:
        m = json.loads(file.read_text())
        if m.get("dataset") != "kresnik/zeroth_korean" or m.get("split") != "test" or not m.get("pairs"):
            p.error("Expected nonempty Zeroth test prior manifest")
        for pair in m["pairs"]:
            blocked.add(str(pair["speaker_id"]))
            prior_text.update(text_key(r["text"]) for r in [pair["reference"], *pair["targets"]])
        checked += 1
    groups, reason, nrows = read_inventory(args.test_parquet)
    planned, pools = select(groups, blocked, prior_text)
    # Stress potential historical overlap without asserting which speakers were used.
    stress = [select(groups, blocked | set(pair), prior_text)[0]
              for pair in combinations(sorted(set(groups) - blocked), 2)]
    print(json.dumps({"source_revision": REV, "parquet_sha256": h, "rows": nrows,
                      "source_speaker_count":len(groups), "header_rejections":dict(reason),
                      "prior_manifests_checked":checked, "excluded_speaker_count":len(blocked),
                      "speakers_with_candidate_by_role":pools, "complete_candidate_bundles":planned,
                      "simulated_two_more_speakers_excluded":{
                          "combinations":len(stress), "min":min(stress, default=None),
                          "max":max(stress, default=None)},
                      "panel_locked":False, "scope":"header and transcript-dedup preflight only"}, indent=2))


if __name__ == "__main__":
    main()
