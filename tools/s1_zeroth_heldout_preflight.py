"""Inventory Zeroth Korean pinned test; never export clips, text or speaker IDs."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
from itertools import combinations
import json
import re
from pathlib import Path
import unicodedata

REV = "1fe937899f828af822293d05e086200946088bdf"


def text_key(value):
    return "".join(c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum())


def canonical_pcm(np, wave, rate):
    if rate != 16000 or wave.ndim != 1 or len(wave) == 0 or not np.isfinite(wave).all():
        return None, "invalid_decoded_pcm"
    if float(np.sqrt(np.mean(wave.astype(np.float64)**2))) < 1e-4:
        return None, "near_silent"
    if float(np.mean(np.abs(wave) >= .999)) > .001:
        return None, "clipping"
    normalized = np.ascontiguousarray(wave, dtype="<f4")
    return hashlib.sha256(normalized.tobytes()).hexdigest(), None


def read_inventory(path, *, decode_pcm=False, prior_pcm=frozenset()):
    import pyarrow.parquet as pq
    import numpy as np
    import soundfile as sf

    tab = pq.ParquetFile(path)
    groups = defaultdict(list)
    reason = Counter()
    ids = set()
    matched_prior = set()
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
            group = groups[str(row["speaker_id"])]
            if not roles and not prior_pcm:
                continue
            digest = hashlib.sha256(wav).hexdigest()
            if decode_pcm:
                samples, rate = sf.read(io.BytesIO(wav), dtype="float32")
                if prior_pcm and rate == 16000 and samples.ndim == 1:
                    probe = hashlib.sha256(np.ascontiguousarray(samples, dtype="<f4").tobytes()).hexdigest()
                    if probe in prior_pcm:
                        matched_prior.add(probe)
                if not roles:
                    continue
                digest, rejected = canonical_pcm(np, samples, rate)
                if rejected:
                    reason[rejected] += 1
                    continue
            group.append((key, t, digest, roles))
    return groups, reason, len(ids), len(matched_prior)


def select(groups, blocked_speakers=frozenset(), blocked_text=frozenset(), blocked_pcm=frozenset()):
    # Inventory only. Apart from blocking known speakers/text, this ensures
    # one distinct reference+short+long bundle per speaker, never cross-role
    # duplicate transcripts or source audio. No quality scores are read.
    text_seen, digest_seen = set(blocked_text), set(blocked_pcm)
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
    p.add_argument("--decode-pcm", action="store_true")
    args = p.parse_args()
    with args.test_parquet.open("rb") as src:
        h = hashlib.file_digest(src, "sha256").hexdigest()
    if h != args.expect_sha256:
        p.error("Unexpected parquet digest")
    blocked, prior_text, prior_pcm, checked = set(), set(), set(), 0
    for file in args.prior_manifest:
        m = json.loads(file.read_text())
        if m.get("dataset") != "kresnik/zeroth_korean" or m.get("split") != "test" or not m.get("pairs"):
            p.error("Expected nonempty Zeroth test prior manifest")
        for pair in m["pairs"]:
            blocked.add(str(pair["speaker_id"]))
            samples = [pair["reference"], *pair["targets"]]
            prior_text.update(text_key(r["text"]) for r in samples)
            if args.decode_pcm:
                for r in samples:
                    digest = r.get("sha256", "")
                    if not re.fullmatch(r"[0-9a-f]{64}", digest):
                        p.error("Expected canonical decoded float32 hash for every historical row")
                    prior_pcm.add(digest)
        checked += 1
    groups, reason, nrows, matches = read_inventory(args.test_parquet, decode_pcm=args.decode_pcm, prior_pcm=prior_pcm)
    planned, pools = select(groups, blocked, prior_text, prior_pcm)
    # Stress potential historical overlap without asserting which speakers were used.
    stress = [select(groups, blocked | set(pair), prior_text, prior_pcm)[0]
              for pair in combinations(sorted(set(groups) - blocked), 2)]
    print(json.dumps({"source_revision": REV, "parquet_sha256": h, "rows": nrows,
                      "source_speaker_count":len(groups), "header_rejections":dict(reason),
                      "prior_manifests_checked":checked, "excluded_speaker_count":len(blocked),
                      "speakers_with_candidate_by_role":pools, "complete_candidate_bundles":planned,
                      "simulated_two_more_speakers_excluded":{
                          "combinations":len(stress), "min":min(stress, default=None),
                          "max":max(stress, default=None)},
                      "panel_locked":False, "historical_pcm_hashes_checked":len(prior_pcm),
                      "historical_pcm_hashes_found_in_source":matches,
                      "scope": ("decoded PCM, clipping and transcript-dedup preflight" if args.decode_pcm
                                else "header and transcript-dedup preflight only")}, indent=2))


if __name__ == "__main__":
    main()
