"""Check step-local CFG timestep modulation reuse using pinned trained Ada layers.

No CFM, full DiT network, end-to-end synthesis, or repo runtime changes.
"""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import statistics
from time import perf_counter
from unittest.mock import patch

import torch

WEIGHTS_SHA = "16c11fc588a9229a479316a11fc0f518087e79773f5271666a90b39d50460407"
SOURCE_SHA = "16caf2cd4c9150254f43d38647571bb610d46d6e01ffe3175384d1c0ffcd040d"
NAMES = ("SinusPositionEmbedding", "TimestepEmbedding", "AdaLayerNormZero", "AdaLayerNormZero_Final")
ROOT = "cfm.estimator."


def load_weights(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS_SHA:
            raise ValueError("Wrong stock v5dev checkpoint")
        f.seek(0)
        zipped = f.read(2) == b"PK"
        if zipped:
            f.seek(0)
        file = f if zipped else io.BytesIO(b"PK" + f.read())
        return torch.load(file, map_location="cpu", weights_only=True)["weight"]


def load_classes(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("Wrong frozen DiT modules source")
    code = ast.parse(raw)
    classes = [x for x in code.body if isinstance(x, ast.ClassDef) and x.name in NAMES]
    if len(classes) != len(NAMES):
        raise ValueError("Missing native classes")
    keep = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)] + classes
    env = {"math": __import__("math"), "torch": torch, "nn": torch.nn}
    exec(compile(ast.fix_missing_locations(ast.Module(body=keep, type_ignores=[])),
                 "<pinned DiT modules>", "exec"), env)
    return env


def section(mod, weights, prefix):
    state = {key.removeprefix(prefix): value for key, value in weights.items() if key.startswith(prefix)}
    mod.load_state_dict(state, strict=True)
    return mod.eval()


def bits(x, y):
    return (x.dtype == y.dtype == torch.float32 and x.shape == y.shape
            and torch.equal(x.contiguous().view(torch.int32), y.contiguous().view(torch.int32)))


def tuple_bits(a, b):
    a = a if isinstance(a, tuple) else (a,)
    b = b if isinstance(b, tuple) else (b,)
    return len(a) == len(b) and all(bits(x, y) for x, y in zip(a, b))


def compare_groups(time_fn, groups):
    # CPU only: candidate guard checks the identical pre-projection SiLU input.
    # This diagnostic check is not to be moved into a hot CUDA loop.
    x = torch.randn(1, 29, 1024)
    y = torch.randn(1, 29, 1024)
    before = torch.random.get_rng_state()
    stock_ms, share_ms, groups_ok = [], [], 0
    distinct_group_projections = 0
    previous = [None] * len(groups)

    def stock(tick):
        t = time_fn(tick)
        u = time_fn(tick)
        if not bits(t,u):
            raise AssertionError("Native timestep repeat differs")
        return [(layer(x, t), layer(y, u)) for layer in groups]

    def candidate(tick):
        nonlocal distinct_group_projections
        t = time_fn(tick)
        answer = []
        for index, layer in enumerate(groups):
            stored, orig = [], layer.linear.forward
            def remember(inp):
                out = orig(inp)
                stored.append((inp.clone(), out))
                return out
            with patch.object(layer.linear, "forward", remember):
                first = layer(x, t)
            if len(stored) != 1:
                raise AssertionError("Unexpected modulation projection calls")
            inp0, projection = stored[0]
            if previous[index] is not None and not bits(projection, previous[index]):
                distinct_group_projections += 1
            previous[index] = projection
            def repeat(inp):
                if not bits(inp0, inp):
                    raise AssertionError("CFG branches differ in timestep modulation input")
                return projection
            with patch.object(layer.linear, "forward", repeat):
                second = layer(y, t)
            answer.append((first, second))
        return answer

    for step in range(32):
        tick = torch.ones(1, dtype=torch.float32) * (step * (1/32))
        order = ((stock, stock_ms),(candidate, share_ms))
        if step % 2:
            order = order[::-1]
        got = {}
        for fn, measured in order:
            start = perf_counter()
            got[fn] = fn(tick)
            measured.append((perf_counter()-start)*1000)
        for (a,b),(c,d) in zip(got[stock], got[candidate]):
            if not tuple_bits(a,c) or not tuple_bits(b,d):
                raise AssertionError("Native Ada branch output changed")
            # The branch-specific x still goes through its own LayerNorm.
            x_a = a[0] if isinstance(a,tuple) else a
            x_b = b[0] if isinstance(b,tuple) else b
            if bits(x_a,x_b) or not (torch.isfinite(x_a).all() and torch.isfinite(x_b).all()):
                raise AssertionError("Invalid feature test or branches conflated")
            groups_ok += 1
    if not torch.equal(before, torch.random.get_rng_state()):
        raise AssertionError("Projection changed RNG")
    return {"steps": 32, "groups_tested": len(groups), "paired_group_outputs_exact": groups_ok,
            "changed_projection_on_adjacent_steps": distinct_group_projections,
            "stock_projection_calls": 2*groups_ok, "shared_projection_calls": groups_ok,
            "isolated_stock_ms_median": statistics.median(stock_ms),
            "isolated_share_ms_median": statistics.median(share_ms), "rng_unchanged": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("modules_source", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--all-blocks", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(13189)
    cls = load_classes(args.modules_source)
    w = load_weights(args.checkpoint)
    indices = tuple(range(22)) if args.all_blocks else (0, 11, 21)
    def build(name, prefix):
        return section(cls[name](1024), w, ROOT+prefix)
    time_fn = build("TimestepEmbedding", "time_embed.")
    groups = [build("AdaLayerNormZero", f"transformer_blocks.{j}.attn_norm.") for j in indices]
    groups.append(build("AdaLayerNormZero_Final", "norm_out."))
    dims = [w[k].numel() for k in w if k.startswith(ROOT+"transformer_blocks.")
            and k.endswith(".attn_norm.linear.weight")]
    assert len(dims) == 22 and set(dims) == {6144*1024}
    total_weights = sum(dims) + w[ROOT+"norm_out.linear.weight"].numel()
    del w
    with torch.inference_mode():
        out = compare_groups(time_fn, groups)
    print(json.dumps(dict(out, full_model_cfg_modulation_weights=total_weights,
                          torch=torch.__version__, threads=torch.get_num_threads(),
                          tested_block_indices=list(indices), synthetic_state=True, device="cpu",
                          output_isolated_layer_only=True, waveform_test=False),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
