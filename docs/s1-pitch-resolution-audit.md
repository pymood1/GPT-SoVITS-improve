# Synthetic pitch resolution check

Run `python -m tools.s1_pitch_resolution_audit` from the repository root.
The fixed experiment uses a 120 Hz harmonic carrier, three start phases,
a known local dip with 12 ms ramps, and a comparison waveform delayed by
100 ms with no dip. The three phases are repeats of one generated signal
family, not three independent speakers.

Detection is a supported paired excess dip of at least 0.5 semitones.
At the 30 ms plateau, detection by depth was **0/3** at 0.75 semitones,
**1/3** at 1.5 semitones, and **3/3** at 3.0 semitones. On these synthetic
signals, all 27 conditions at 60–240 ms were detected. All 36 had sufficient
alignment and voicing. Shifted neutral controls had 0/3 false indications.
The 30 ms condition can be **supported yet missed**: its estimate is pulled
toward the surrounding region by the analysis windows. Absence of a
detected dip does not establish absence of an audible artifact.

The long-dip baseline windows sit outside the perturbation including
analysis-frame margins. This measures sensitivity on programmed signals,
not speech recall, human naturalness, or TTS improvements. Do not change
production model/quality settings based on it.
