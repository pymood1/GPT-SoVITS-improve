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
