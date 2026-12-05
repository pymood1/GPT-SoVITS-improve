"""Summarize the locked V48 historical pair with the newer guarded scorer."""
import argparse
import json
from pathlib import Path

from tools.s1_pitch_wav import compare_wavs

ARMS = {"candidate": "ref02-text03-round14.wav", "control": "ref02-text03-teacher.wav"}
# Explicit, unchanged windows of the prior archived analysis, end exclusive.
WINDOWS = {"before": (198, 205), "dip": (209, 214), "after": (214, 219)}


def run(root):
    a = root / ARMS["candidate"]
    b = root / ARMS["control"]
    return {
        "research_only": True,
        "human_listening_performed": False,
        "scorer": "guarded_wav_v49",
        "candidate_vs_teacher": compare_wavs(a, b, WINDOWS),
        "candidate_self_control": compare_wavs(a, a, WINDOWS),
        "teacher_self_control": compare_wavs(b, b, WINDOWS),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.folder), sort_keys=True, allow_nan=False))
    except Exception as exc:
        parser.exit(2, f"V49 guarded comparison failed ({type(exc).__name__}).\n")


if __name__ == "__main__":
    main()
