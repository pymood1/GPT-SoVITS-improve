# Offline evaluation and observer hardening (V26 queue)

Original kernel 46255885879 remains queued at 14:02:51 UTC, observer run 46270628250. No GPU resubmission. V26 code remains pinned to 0fb93e8dbdbcbfd55507a8168d9967ef491f0b4a.

Fix: the previous analyzer always compared against native cfg13, which does not isolate recovery from a quiet input. For V26, validate 160 cases, two seeds, eight speakers, two texts, five matched arms, all workers successful, fixed-token and target-length parity, RMS attenuation and bounded gains. Report separate native/quiet_raw contrasts, per-speaker micro-CER deltas and exploratory cluster bootstrap intervals. No automatic release gate; artificial attenuation preserves SNR and is not real low-SNR evaluation.

Observer allowlist now includes missing V25 late-guidance and V26 quiet arms, preserving numeric-only output. Existing pinned GPU kernel still uses its old emitter, so missing terminal backup arms cannot be restored by this change alone; recover full result JSON. CPU selftests added to existing shared suite. No fresh performance claim and no stable branch changes.
