# Research-only pitch ambiguity diagnostic

Run `python -m unittest discover -s tests -p 'test_s1_pitch_guard.py' -v`
from the repository root with NumPy installed.

The original V48 scorer uses the largest autocorrelation peak of a 50 ms frame.
A stationary 120 Hz fundamental at one fifth of its 240 Hz harmonic can
produce a high-scoring 239 Hz reading. This diagnostic leaves that frame
octave-ambiguous when a twice-longer period is materially more consistent
after correcting for overlap length. This is intentional abstention, not pitch repair.

Synthetic tests cover phase-varying weak fundamentals, true 240 Hz,
a true 120-to-109 Hz change, gain changes, noise, silence and abstention.
These are controls, not estimates of real-world false-positive rates.
The thresholds are provisional; below a sufficiently weak fundamental
there is not enough evidence to distinguish a low missing fundamental
from an actual higher pitch. This guard does not fix every octave error.

This does not change V48, TTS inference, weights or the released setup.
Next: calibrate on held-out natural speech, require independently supported
local alignment, deduplicate matched frames before summarizing, and report
coverage/abstentions alongside results. Do not present a pitch difference
as a human naturalness judgment.

## Matched windows

`tools.s1_pitch_pair.summarize_pair` is a separate pairing stage, not used
by the old V48 run. Feed it guarded frame results from both signals and
forward DTW path entries (candidate index, control index, normalized
distance). Pass non-overlapping candidate index windows. Each center is
used once, including at adjacent window boundaries. These overlapping
frames still are not statistically independent observations.

The stage reports unique alignment and joint voicing coverage, and
withholds pitch deltas if either falls below 80% of requested centers
or fewer than five are available. Above the alignment gate an ambiguous
frame blocks scoring, rather than being silently dropped. Cost and
coverage limits are provisional, not speech-calibrated; a supported
result is a descriptive pitch comparison, not a naturalness claim.

Run both suites with
`python -m unittest discover -s tests -p 'test_s1_pitch_*.py' -v`.

## WAV entry point

From the repository root, with NumPy and SciPy installed:

```sh
python -m tools.s1_pitch_wav candidate.wav control.wav --before 1.98 2.05 --dip 2.09 2.14 --after 2.14 2.19
```

Use only matched clips whose prompt, reference, and intended conditions are
known. The tool does not verify their provenance. Inputs must be native
48 kHz mono PCM16, 1–15 seconds. Window bounds are on the candidate's
10 ms grid and ends are exclusive. The output contains only numeric
summaries, statuses and counts, not audio or filenames.

The portable cepstral features and penalized time alignment are not
numerically equivalent to V48's librosa pipeline. The small warp penalty
reduces alignment collapse around a register change; raw feature cost and
coverage still gate evidence separately. Both the penalty and reliability
thresholds need calibration on held-out speech before any quality claim.
