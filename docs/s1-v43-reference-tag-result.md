# V43: no confirmed frequency-specific transfer; input power insufficient for the joint criterion

[Actions 47321106786](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/47321106786), job 145000653096, numeric artifact 15840968126, executable eaa09fa417d8a85b402b8c30ad54acf89245227c. Four locked cases at stock native v5dev: exact sham clone matched on 4/4. No training or production change. Read alongside the [predeclared method](s1-v43-reference-tag-method.md).

| Point | 504 Hz own vs clean | 504 Hz own vs wrong | 616 Hz own vs clean | 616 Hz own vs wrong | Joint positive |
|---|---:|---:|---:|---:|---:|
| Tagged input | +1.89 to +12.08 | +1.89 to +12.08 | +1.24 to +11.73 | +1.24 to +11.73 | 0/4 |
| Generated output | −2.15 to +5.83 | +2.08 to +5.95 | +2.18 to +5.20 | +1.50 to +5.40 | 0/4 |

Contrasts are dB of local line prominence. Input wrong-tag contrasts were essentially zero (under 0.00002 dB); output wrong-tag changes ranged −8.11 to +1.75 dB at 504 and −3.12 to +1.59 dB at 616. A response to changed conditioning does not by itself demonstrate transfer of the injected frequency. These are ranges across cases: maxima may belong to different utterances and must not be combined into one successful case.

The specified joint output rule was not met. The same joint +3 dB contrasts were also not met at input, despite clear isolated positive movements at each frequency somewhere. Therefore don't conclude that the raw-reference-mel pathway prevents transfer in general or that the original noise comes from another stage. Preserve this result and thresholds. Before a new GPU request, preflight the full fixed panel on CPU and verify readily detectable paired tags at both original waveform and actual reference-mel path, with a bounded dose and exact controls. Use a separately preregistered mechanism replicate rather than claiming improvement, tuning the completed experiment or selecting a favorable subset afterward.
