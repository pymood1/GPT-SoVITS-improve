# Neutral controls for guarded pitch diagnostics

`python -m tools.s1_pitch_neutral_audit <licensed-clip.wav> [more.wav ...]`

Use one to four distinct, licensed 3–14 second mono PCM16 clips, at
16 or 48 kHz. Preselect the clips before reviewing outputs. Do not use the
user-marked round14 clip to tune this diagnostic. For each clip, use three
window trios at fixed fractions (30%, 50%, 70%) and compare native identity,
0.62× gain with integer rounding, and a 100 ms zero-pad delay. These are
neutral controls: none is intended to change local pitch. No settings in
the earlier guard or pair stage are changed.

Read attempted, supported, and false-delta counts jointly. A false delta
here is a supported absolute excess dip of at least half a semitone, a
provisional precision threshold, not an audible quality boundary.
Abstentions are not successes or errors, and reason counts can overlap.
Windows from one clip are not independent; small per-run counts cannot
establish generalization. This script does not establish detection
sensitivity or human naturalness and exports aggregate JSON only.
