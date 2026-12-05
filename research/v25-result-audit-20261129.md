# V25 recovered result audit

Recovered from [observe job](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/46192671432), job 141143934303, original kernel run 46177409316. Terminal JSON parsed directly. No new GPU submission.

```json
{
  "status": "completed",
  "code_sha": "55c3297f81ae378064ff37a528d79c8061a41d79",
  "cases": 192,
  "parity": true,
  "workers": {
    "eval0": 0,
    "eval1": 0,
    "ko-asr": 0,
    "ko-speaker": 0
  },
  "seconds": 2589.148,
  "corpus": {
    "ko_test_speakers": 8,
    "ko_fresh_relative_to_v17_v19_v23": true,
    "ko_source_split": "train",
    "ko_sample_rate": 16000,
    "pretraining_overlap": "unknown",
    "ko_excludes_v24": true
  },
  "metrics": [
    {
      "arm": "cfg13",
      "cer": 0.07849829351535836,
      "sv": 0.8258003648370504,
      "sec": 19.281107956343746,
      "hf": 0.0015755057140166735,
      "seedCER": [
        0.10068259385665529,
        0.05631399317406143
      ],
      "better": 0,
      "worse": 0,
      "svBetter": 0
    },
    {
      "arm": "cfg13late",
      "cer": 0.08532423208191127,
      "sv": 0.823855634778738,
      "sec": 16.918251541375014,
      "hf": 0.00165278037151096,
      "seedCER": [
        0.11262798634812286,
        0.05802047781569966
      ],
      "better": 2,
      "worse": 3,
      "svBetter": 2
    },
    {
      "arm": "gain13",
      "cer": 0.08873720136518772,
      "sv": 0.8284741155803204,
      "sec": 19.242459398468757,
      "hf": 0.0015037402824806616,
      "seedCER": [
        0.10580204778156997,
        0.07167235494880546
      ],
      "better": 2,
      "worse": 4,
      "svBetter": 5
    },
    {
      "arm": "gain13late",
      "cer": 0.09215017064846416,
      "sv": 0.8272110614925623,
      "sec": 17.064616866531274,
      "hf": 0.0015955322380018172,
      "seedCER": [
        0.08532423208191127,
        0.09897610921501707
      ],
      "better": 2,
      "worse": 3,
      "svBetter": 3
    },
    {
      "arm": "gain16",
      "cer": 0.09300341296928327,
      "sv": 0.8281354140490294,
      "sec": 19.3090723105,
      "hf": 0.001401364255648728,
      "seedCER": [
        0.09897610921501707,
        0.08703071672354949
      ],
      "better": 2,
      "worse": 6,
      "svBetter": 4
    },
    {
      "arm": "gain16late",
      "cer": 0.09897610921501707,
      "sv": 0.8275581486523151,
      "sec": 17.048530149281255,
      "hf": 0.0014412094089948503,
      "seedCER": [
        0.10238907849829351,
        0.09556313993174062
      ],
      "better": 2,
      "worse": 6,
      "svBetter": 3
    }
  ]
}
```

CER is micro-averaged; SV, seconds and HF are row means. Cluster counts compare eight reference speakers against cfg13. Two seeds are repeated measures, not independent speakers. Compare within V25, not raw CER across different corpora. Fixed-token results do not establish V1 ZIP performance or perceptual quality. Do not promote unconditional gain16late based on V24 alone. Next: examine paired reference RMS dependence and prioritize quality-preserving speed interventions; use existing waveforms for blind listening before any stable promotion. Preserve main. No new GPU request in this commit.
