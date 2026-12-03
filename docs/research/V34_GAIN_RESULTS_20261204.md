# V34: input gain changes semantic tokens, but is not a robust fix

[Original submission](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/47106443258) timed out while polling; [read-only recovery](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/47121997626/attempts/6) recovered the same kernel's aggregate result without another GPU launch. Code `861c9a2c72394aac8eb3e52bf6e53e9f4a9e9f31`, locked V33 manifest `c7751e2cec9105633c6429a1ba08af205d2f2adc8819402c8f51be4b8f8451e7`. All 16 held-out clips and 192 reference characters covered per arm by both pinned ASRs; V33 raw/oracle control counts reproduced exactly. No training or listening-quality claim.

| Measure | Oracle | Oracle + training-style gain |
| --- | ---: | ---: |
| Whisper errors / 192 | 72 (37.50%) | 63 (32.81%) |
| Whisper p90 CER / cases ≥ 50% | 93.75% / 6 | 93.75% / 4 |
| XLS-R errors / 192 | 106 (55.21%) | 97 (50.52%) |
| XLS-R p90 CER / cases ≥ 50% | 112.50% / 11 | 88.75% / 11 |
| Mean speaker cosine to actual target | .55233 | .54389 |

Token agreement weighted by frame count was 63.66%; none of the 16 sequences matched exactly. One clip improved in both ASRs, zero worsened in both, and three moved in opposite directions. Whisper's total is sensitive to individual clips: deleting any one gives a gain-minus-control count from −22 to +9. In particular the largest benefit saved 18 errors, twice the net savings of nine. XLS-R remained favorable under every single-clip deletion (−10 to −6 errors). This treatment is gain only at 16 kHz, not full preprocessing parity.

**Decision:** gain is a material factor in token extraction, but the 16-clip evidence does not justify adopting this gain policy, loosening V32 gates, or bulk generation. The next distinct test holds extraction fixed and measures the role of conditioning speaker on the same token path. Require at least eight cases with real decoded duration and frontend phone matching, distinct transcripts from all targets, and identical downstream checkpoints and seeds; use a new prelocked independent panel if the existing panel does not have enough exact pairs. Treat any favorable result as discovery until fresh validation.
