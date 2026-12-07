"""Optional CPU check of the checked-out native export without loading a model."""
import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple

import numpy as np
from scipy.io.wavfile import read

from tools.s1_v41_stage import probe_native_postprocess


def run(path):
    import torch

    # Compile only the known native method from this checkout. Avoid importing
    # the model and its dependencies just to exercise the no-SR export branch.
    source = Path(__file__).resolve().parents[1] / "GPT_SoVITS/TTS_infer_pack/TTS.py"
    klass, = [n for n in ast.parse(source.read_text(encoding="utf-8")).body
              if isinstance(n, ast.ClassDef) and n.name == "TTS"]
    method, = [n for n in klass.body
               if isinstance(n, ast.FunctionDef) and n.name == "audio_postprocess"]
    scope = dict(torch=torch, np=np, List=List, Tuple=Tuple)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), scope)
    rate, pcm = read(path)
    if rate != 48000 or pcm.dtype != np.int16 or pcm.ndim != 1:
        raise ValueError("Expected verified 48 kHz mono PCM16 control")
    stats = {}
    for dtype in (torch.float32, torch.float16):
        fake = SimpleNamespace(precision=dtype, configs=SimpleNamespace(device="cpu"))
        def export(*args, **kwargs):
            return scope["audio_postprocess"](fake, *args, **kwargs)
        r = probe_native_postprocess(export, torch.tensor(pcm/32768., dtype=dtype))
        stats[str(dtype)] = r
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control_wav", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.control_wav), allow_nan=False))
