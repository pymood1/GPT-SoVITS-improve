# V50 stock v5dev exact-cache benchmark

This is one bounded private Kaggle T4 pilot, not training or release approval.
It fetches the pinned speed-code commit, uses its pinned stock checkpoint
checks, and measures one archived, licensed Korean reference reused across
six matched seeds. Raw source/work files remain in the notebook workspace
and are not artifacts. The sole output is status and aggregate metrics.

It accepts the existing Zeroth Korean held-out archive only after verifying
the producing run, manifest/source license, reference WAV digest and native
format. Runtime is checked after setup, and the final report uses a strict
metric schema. No V1/V2 parameters are mounted. Baseline repeat, bit-exact PCM,
and per-request cache-hit controls all have to pass before timings are
reported. Treat any speed delta on T4 as T4-only, not a Windows or broadcast
latency claim.

Before submitting: verify no related active GPU kernel, quota/no cost, and
the mounted manifest identity. Do not resubmit on a queue/polling issue.
