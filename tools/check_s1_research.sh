#!/usr/bin/env bash
set -euo pipefail
python -m py_compile GPT_SoVITS/AR/models/s1_next.py tools/train_s1_next.py tools/prepare_s1_next_fleurs.py tools/train_s1_next_bridge_pilot.py GPT_SoVITS/module/s1_next_bridge.py tools/kaggle_s1_next_pilot.py tools/kaggle_s1_next_waveforms.py tools/evaluate_s1_next_waveforms.py tools/train_s1_next_prompt.py tools/kaggle_s1_next_repair.py tools/train_s1_next_ddp.py tools/kaggle_s1_next_scale.py tools/kaggle_s1_next_convergence.py tests/test_s1_next_ddp.py
python tests/test_s1_next.py -v
python tests/test_s1_next_efficiency.py -v
python tests/test_s1_next_waveforms.py -v
python tests/test_s1_next_ddp.py -v
python -m py_compile tools/audit_s1_next_transfer.py tools/kaggle_s1_next_transfer_audit.py
PYTHONPATH=.:GPT_SoVITS python tools/audit_s1_next_transfer.py --selftest
python -m py_compile tools/train_s1_progressive_ffn.py tools/kaggle_s1_progressive_ffn.py
PYTHONPATH=.:GPT_SoVITS python tools/train_s1_progressive_ffn.py --selftest
python -m py_compile tools/train_s1_progressive_stack.py tools/kaggle_s1_progressive_stack.py
PYTHONPATH=.:GPT_SoVITS python tools/train_s1_progressive_stack.py --selftest
python -m py_compile tools/train_s1_joint_ffn.py tools/kaggle_s1_joint_ffn.py
PYTHONPATH=.:GPT_SoVITS python tools/train_s1_joint_ffn.py --selftest
python -m py_compile tools/train_s1_fullwidth_ffn.py tools/kaggle_s1_fullwidth_ffn.py tools/evaluate_s1_stack_waveforms.py tools/score_s1_stack_waveforms.py
PYTHONPATH=.:GPT_SoVITS python tools/train_s1_fullwidth_ffn.py --selftest
python -m py_compile tools/audit_s1_stack_kv.py tools/kaggle_s1_stack_kv.py
PYTHONPATH=.:GPT_SoVITS python tools/audit_s1_stack_kv.py --selftest
python -m py_compile tools/train_s1_affine_rms.py tools/kaggle_s1_affine_rms.py tools/score_s1_fp32_asr.py
PYTHONPATH=.:GPT_SoVITS python tools/train_s1_affine_rms.py --selftest
python -m py_compile tools/train_s1_rms_polish.py tools/evaluate_s1_rms_waveforms.py tools/kaggle_s1_rms_polish.py
PYTHONPATH=.:GPT_SoVITS python tools/train_s1_rms_polish.py --selftest
python -m py_compile tools/kaggle_s1_rms_listen.py tools/evaluate_s1_rms_listen.py
PYTHONPATH=.:GPT_SoVITS python tools/kaggle_s1_live_status.py --selftest
python -m py_compile tools/s1_waveform_frontend.py
python tools/s1_waveform_frontend.py
python -m py_compile tools/s1_inference_export.py
PYTHONPATH=.:GPT_SoVITS python tools/s1_inference_export.py
python -m py_compile tools/s1_rank_adaptive_ffn.py
PYTHONPATH=.:GPT_SoVITS python tools/s1_rank_adaptive_ffn.py

# Paired multi-arm screening analysis: stdlib-only, no GPU or data access.
python -m py_compile tools/analyze_s1_s2_screening.py
python tools/analyze_s1_s2_screening.py --selftest
python tools/audit_s1_fixed_token_ceiling.py --selftest
python tools/s1_native_stop_trace.py --selftest
python tools/s1_ko_replay_diagnostic.py --selftest
python tools/audit_s1_practical_release.py --selftest
python tools/s1_pilot_registry.py
python tools/s1_practical_pair_runner.py --selftest
python -m py_compile tools/s1_practical_pair_runner.py
python -m py_compile tools/s1_ko_replay_diagnostic.py

python -m py_compile tools/s1_masked_refinement.py
PYTHONPATH=. python tools/s1_masked_refinement.py

python -m py_compile tools/s1_stock_ab_v28.py tools/kaggle_s1_s2_ko_factorial_v24.py tools/s1_s2_ko_factorial_v24.py
PYTHONPATH=. python tools/s1_stock_ab_v28.py --selftest

python -m py_compile tools/s1_synthetic_dataset.py
PYTHONPATH=.:GPT_SoVITS python tools/s1_synthetic_dataset.py

python -m py_compile tools/kaggle_s1_synthetic_preflight.py tools/s1_synthetic_preflight.py

python -m py_compile tools/kaggle_s1_synthetic_mixed_v30.py tools/s1_synthetic_mixed_v30.py
PYTHONPATH=.:GPT_SoVITS python tools/s1_synthetic_mixed_v30.py --selftest

python -m py_compile tools/s1_adaptive_ko_corpus.py
PYTHONPATH=. python tools/s1_adaptive_ko_corpus.py

python -m py_compile tools/s1_generalization_audit.py
python tools/s1_generalization_audit.py --selftest

python -m py_compile tools/s1_synthetic_scale_v31.py tools/kaggle_s1_synthetic_scale_v31.py
PYTHONPATH=. python tools/s1_synthetic_scale_v31.py --selftest

python -m py_compile tools/s1_v31_audit.py
PYTHONPATH=. python tools/s1_v31_audit.py --selftest

python -m py_compile tools/s1_v31_ratio_calibration.py
python tools/s1_v31_ratio_calibration.py --selftest

python -m py_compile tools/s1_short_real_inventory.py
python tools/s1_short_real_inventory.py --selftest

python -m py_compile tools/s1_cv17_short_real_inventory.py
python tools/s1_cv17_short_real_inventory.py --selftest

# Archived CV17 audio path: syntax only; active calibration moved to pinned CV22.\npython -m py_compile tools/s1_cv17_audio_preflight.py

python -m py_compile tools/s1_short_source_survey.py
python tools/s1_short_source_survey.py --selftest

python -m py_compile tools/s1_cv22_short_real_inventory.py
python tools/s1_cv22_short_real_inventory.py --selftest

# CV22 audio selftest is run locally and in the authenticated CPU preflight with packaged ffmpeg.\npython -m py_compile tools/s1_cv22_audio_preflight.py

python -m py_compile tools/s1_real_token_fence.py
python tools/s1_real_token_fence.py --selftest

python -m py_compile tools/s1_screened_scale_v32.py tools/kaggle_s1_screened_scale_v32.py tools/score_s1_xlsr_asr.py
PYTHONPATH=. python tools/s1_screened_scale_v32.py --selftest
python tools/score_s1_xlsr_asr.py --selftest

python - <<'PY'
from pathlib import Path
s=Path("tools/kaggle_s1_screened_scale_v32.py").read_text()
assert '+"\\\\n"' not in s, "V32 JSONL writer contains literal backslash-n"
assert s.count('+"\\n"') >= 3, "V32 JSONL newline writes missing"
print("V32 JSONL newline source contract passed")
PY

# Native S1-to-S2 boundary, scoped RNG and exact PCM replay guard.
python -m unittest discover -s tests -p "test_s1_v38*.py"

python -m unittest discover -s tests -p "test_s1_v39*.py"
