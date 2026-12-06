"""Run the native v5dev reference encoder on CPU synthetic inputs; no checkpoints."""
import argparse
import ast
import json
from pathlib import Path
import statistics
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F


def make_native_reference(root, *, model_config=None):
    sys.path.insert(0, str(root / "GPT_SoVITS"))
    from module import commons, modules, attentions
    from module.mrte_model import MRTE
    from module.quantize import ResidualVectorQuantizer
    from text import symbols as symbols_v1, symbols2 as symbols_v2

    # Extract the original encoder classes and dependency-free constructor
    # prefix. Deliberately do not load the DiT, vocoder or trained weights.
    path = root / "GPT_SoVITS/module/models.py"
    parsed = ast.parse(path.read_text())
    classes = {node.name: node for node in parsed.body if isinstance(node, ast.ClassDef)}
    cls = classes["SynthesizerTrnV3"]
    methods = {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}
    init = methods["__init__"]
    positions = [i for i, stmt in enumerate(init.body)
                 if isinstance(stmt, ast.Assign) and any(
                     isinstance(target, ast.Name) and target.id == "dit" for target in stmt.targets
                 )]
    if len(positions) != 1 or not positions[0]:
        raise ValueError("Expected a single native DiT boundary")
    init.body = init.body[:positions[0]]
    cls.body = [init, methods["decode_encp"]]
    scope = dict(nn=nn, torch=torch, F=F, commons=commons, modules=modules, attentions=attentions,
                 symbols_v1=symbols_v1, symbols_v2=symbols_v2, MRTE=MRTE,
                 ResidualVectorQuantizer=ResidualVectorQuantizer)
    keep = [classes["TextEncoder"], classes["Encoder"], cls]
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), scope)
    cfg = model_config or json.loads((root / "GPT_SoVITS/configs/s2.json").read_text())
    kwargs = dict(cfg["model"])
    if model_config is None and kwargs["semantic_frame_rate"] != "25hz":
        raise ValueError("Synthetic lengths are specified for 25 Hz semantic tokens")
    kwargs.update(version="v5dev", semantic_frame_rate="25hz")
    if model_config is not None:
        kwargs["n_speakers"] = cfg["data"]["n_speakers"]
    return scope["SynthesizerTrnV3"](
        spec_channels=cfg["data"]["filter_length"] // 2 + 1,
        segment_size=cfg["train"]["segment_size"] // cfg["data"]["hop_length"],
        **kwargs
    ).eval()


def check(condition, reason):
    if not condition:
        raise AssertionError(reason)


def equal_fp32_bits(a, b):
    return (a.dtype == b.dtype == torch.float32 and a.shape == b.shape
            and torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)))


def measure(engine, secs, repeats):
    ref = torch.randn(1, 1025, secs * 50)
    codes = torch.randint(1024, (1, 1, secs * 25))
    phones = torch.randint(60, (1, secs * 6))
    targets = [(torch.randint(1024, (1, 1, 48)), torch.randint(60, (1, 16)))
               for _ in range(3)]
    inputs = (codes, phones, ref)
    pristine = [x.clone() for x in inputs]
    rng = torch.random.get_rng_state()
    memo = engine.decode_encp(*inputs)
    check(torch.equal(rng, torch.random.get_rng_state()), "Reference consumed CPU RNG")
    previous = []
    for i in range(repeats):
        rng = torch.random.get_rng_state()
        start = time.perf_counter()
        observed = engine.decode_encp(*inputs)
        previous.append((time.perf_counter() - start) * 1e3)
        check(torch.equal(rng, torch.random.get_rng_state()), "Reference consumed CPU RNG")
        check(all(equal_fp32_bits(a, b) for a,b in zip(memo,observed)), "Reference tensor mismatch")
        check(all(torch.isfinite(t).all().item() for t in observed), "Nonfinite reference tensor")
        if i < len(targets):
            code, phone = targets[i]
            reused = engine.decode_encp(code, phone, ref, memo[1])
            held = engine.decode_encp(code, phone, ref, observed[1])
            check(all(equal_fp32_bits(a, b) for a,b in zip(reused,held)), "Target latent mismatch")
    check(all(torch.equal(a,b) for a,b in zip(inputs,pristine)), "Reference input was mutated")
    # Probe change sensitivity, not a cache key test: no cache is installed.
    updates = {"codes": (codes.add(1).remainder(1024), phones, ref),
               "phones": (codes, phones.add(1), ref),
               "spectrum": (codes, phones, ref * .72 + .13)}
    changed = {}
    for key, args in updates.items():
        new = engine.decode_encp(*args)
        changed[key] = [not equal_fp32_bits(a,b) for a,b in zip(memo,new)]
        check(changed[key][0], f"Fixture insensitive to {key}")
    return {"synthetic_reference_seconds": secs, "reference_repeats": repeats,
            "identical_reference_pairs": repeats, "identical_target_feature_pairs": len(targets),
            "cpu_rng_unchanged": True, "input_unchanged": True,
            "median_reference_ms": statistics.median(previous),
            "change_seen_in_feature_and_speaker": changed}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--repeats", type=int, default=6)
    args = p.parse_args()
    if not 3 <= args.repeats <= 24:
        p.error("--repeats must be 3–24")
    torch.set_num_threads(2)
    torch.manual_seed(74321)
    engine = make_native_reference(args.root.resolve())
    # An untrained native quantizer may start with an all-zero table.
    # Populate a synthetic codebook so changed token IDs are distinguishable.
    engine.quantizer.vq.layers[0]._codebook.embed.normal_(0, .1)
    # Ordinary inference-style path, not training or end-to-end generation.
    with torch.no_grad():
        rows = [measure(engine, sec, args.repeats) for sec in (3, 6, 10)]
    print(json.dumps({"torch": torch.__version__, "threads":2,
                      "scope":"native S2 reference/target encoders, random weights, synthetic tensors, CPU",
                      "cases": rows}, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
