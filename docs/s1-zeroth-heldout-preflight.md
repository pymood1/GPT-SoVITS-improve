# Held-out Korean evaluation: Zeroth feasibility, not a locked panel

[OpenSLR 40](https://www.openslr.org/40/) distributes Zeroth Korean under CC BY 4.0 (Zeroth Project, Lucas Jo and Wonkyum Lee). The [pinned mirror](https://huggingface.co/datasets/kresnik/zeroth_korean/tree/1fe937899f828af822293d05e086200946088bdf/data) provides test parquet SHA-256 `2f6382b902622ede1bf35e5a167a9b06b0f1b8c896e1947324b8b5180fca7502`.

Read the original 457 headers and transcripts to verify feasibility. All 10 speakers had distinct pairs of short and long targets and their own suitable reference, with no normalized transcript or identical audio bytes reused in the selected candidate bundles. References were 3–10 seconds and at least 20 normalized characters; short targets 3–8 seconds and up to 35 characters; long targets 8–18 seconds and at least 50 characters. All 45 ways of provisionally excluding any two speakers still left eight feasible bundles. This is only a speaker-exclusion stress result: it does not test cross-history transcript/audio duplication or prove any particular candidate new.

Before locking: supply verified historical Zeroth test manifests with `--prior-manifest` so previous speakers and text are excluded; inventory the actual baseline/candidate training and prior tuning sources separately. Preserve blocked sets and cross-release canonical waveform checks privately, verify decoded waveforms and clipping/noise on new candidates, require sufficient speaker blocks or abstain (do not loosen rules on score output). In a limited budget, prefer six held-out speakers × two target lengths × three matched seeds per model (72 clips) over more repeats from the same four cases. Run both recognizers with native human controls and a blinded naturalness subset. Real coverage or model-training disjointness cannot be asserted before the manifest check. No audio, text, original IDs, candidate scores or panel lock are published here.

[Aggregate preflight](s1-zeroth-heldout-preflight.json).

## Rechecked against the real V17 history

CPU-only workflow 47608653478 recovered the exact version 1 V17 guard manifest, verified the prior worker identity, and excluded its two test speakers and their known transcripts before re-running the same pinned parquet inventory. **Eight** reference/short/long bundles remained. Across all 28 ways of removing another two speakers, **six** remained each time. Neither this stress check nor the V17 exclusion proves the candidate was unseen by training or by other experiments. The next panel still needs a cross-history check and decoded-audio validation before it can be locked.

[Sanitized V17 exclusion summary](s1-zeroth-v53-panel-exclusion.json).

## Decoded audio screen

Optional `--decode-pcm` hashes the canonical 16 kHz mono float32 samples rather than the container bytes, and rejects near-silence or excessive full-scale clipping. A test confirms that WAV and FLAC files with identical decoded PCM match despite different bytes. When a validated historical Zeroth manifest is supplied, decoded digests are also blocked using its original decoded `sha256`, not its generated WAV checksum. This is exact duplication only, not a resampling/near-duplicate detector or human quality review.

The public test parquet alone retained all ten feasible bundles under the decoded screen, with no rejected eligible audio. [Decoded-only results](s1-zeroth-decoded-preflight.json) have zero history hashes; they do not replace the earlier real V17 speaker/text exclusion. Re-run both checks together against the private pinned archive before locking the panel.

## V17 PCM cross-check

CPU-only [workflow 47615870299](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/47615870299) matched all six canonical historical hashes in the pinned source and excluded their speakers, transcripts, and exact decoded audio. Eight bundles remained. This validates the V17 exclusion, not every previous test. The documented V19 test contains four additional speakers and must be checked before counting independent speakers. If this test split no longer supports six fresh speakers, do not reuse them or shrink the threshold after seeing scores; look for an independent licensed Korean corpus, and verify candidate training provenance separately.

[Sanitized PCM cross-check](s1-zeroth-v53-pcm-crosscheck.json).

## V17 and V19 combined overlap

The [CPU-only workflow 47618474571](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/47618474571) matched 18 of 18 distinct archived PCM digests against the pinned source, excluding six historical test speakers and known text/PCM duplicates. Only four valid bundles remain, less than the six-speaker minimum. Zeroth can still serve as a limited regression set but cannot be the proposed generalization panel by itself. No tuning or upstream training provenance has been certified. [Sanitized counts](s1-zeroth-v53-v19-overlap.json).

## Known replay and solver history

[CPU-only workflow 47625871260](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/47625871260) verified the manifests for V17 Korean replay training and V24 solver evaluation. On rows surviving the V17/V19 test exclusions, V17 replay still shared **five normalized transcripts**, despite no shared speaker or exact decoded audio. V24 had no measured overlap on these rows. Blocking both additional sources left four feasible bundles: fewer texts but the same remaining speaker count. This is why speaker-only exclusion is insufficient. The dataset remains a limited regression source, not a locked generalization panel. [Aggregate provenance record](s1-zeroth-known-provenance.json).
