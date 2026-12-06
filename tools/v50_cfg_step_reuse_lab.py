"""Research-only adapter for the frozen stock v5dev DiT estimator.

Only original Linear outputs in the same positive→negative CFG step are
reused. CPU fixture uses a synchronous bit audit; experimental CUDA audit
reduces comparison flags at the end. Use a private synchronous engine.
"""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from threading import get_ident
from unittest.mock import patch

import torch
from torch.nn.modules import module as module_hooks


@dataclass
class Counts:
    matched_steps: int = 0
    hits: int = 0
    misses: int = 0


def local_hooks(mod):
    return mod._forward_pre_hooks or mod._forward_hooks or mod._backward_hooks


def bitwise(x, y):
    return (x.dtype == y.dtype == torch.float32 and x.shape == y.shape and x.device == y.device
            and torch.equal(x.contiguous().view(torch.int32), y.contiguous().view(torch.int32)))


def reuse_cpu_step(estimator, capture=None):
    return _reuse_step(estimator, torch.device("cpu"), "cpu", capture)


def reuse_t4_step(estimator, *, audit):
    if type(audit) is not bool or torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) not in (
            "Tesla T4", "NVIDIA T4", "NVIDIA Tesla T4"):
        raise ValueError("Expected explicitly selected single T4 lab")
    return _reuse_step(estimator, torch.device("cuda:0"), "cuda" if audit else "none", None)


@contextmanager
def _reuse_step(estimator, device, audit, capture):
    """Context covers native CFM calls on one private engine and execution stream."""
    if (estimator.training or estimator.d_embed is not None
            or estimator.depth != 22 or "forward" in vars(estimator)):
        raise ValueError("Expected native eval v5dev DiT")
    targets = [b.attn_norm.linear for b in estimator.transformer_blocks] + [estimator.norm_out.linear]
    if (len(targets) != 23 or len({id(m) for m in targets}) != 23
            or any(type(m) is not torch.nn.Linear or "forward" in vars(m)
                   or m.training or m.weight.device != device or m.weight.dtype != torch.float32
                   for m in targets)
            or any(local_hooks(mod) for mod in estimator.modules())
            or module_hooks._global_forward_hooks or module_hooks._global_forward_pre_hooks):
        raise ValueError("Expected ordinary isolated FP32 Linear modules")

    owner = get_ident()
    phase = None
    pending = None
    slots = {}
    stats = Counts()
    audits = []
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    math_context = (torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32)

    def active():
        return (get_ident() == owner and torch.is_inference_mode_enabled()
                and not torch.is_autocast_enabled(device.type)
                and (torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32) == math_context
                and (stream is None or torch.cuda.current_stream(device) == stream))

    def stamp(m):
        return (id(m.weight), m.weight._version, id(m.bias),
                m.bias._version if m.bias is not None else None, m.training)

    def wrap_linear(index, layer):
        original = layer.forward

        def linear(inp):
            key_layout = (inp.device, inp.dtype, inp.shape, inp.stride())
            if (get_ident() != owner or inp.device != device or inp.dtype != torch.float32
                    or inp.shape != (1, 1024) or phase is None):
                return original(inp)
            if phase == 0:
                out = original(inp)
                if index in slots:
                    # Same layer invoked twice in one forward: no reuse.
                    slots[index] = None
                else:
                    slots[index] = (key_layout, inp if audit != "none" else None, out, stamp(layer))
                return out
            prior = slots.pop(index, None)
            if (prior is None or prior[0] != key_layout or prior[3] != stamp(layer)
                    or (audit == "cpu" and not bitwise(inp, prior[1]))):
                stats.misses += 1
                return original(inp)
            if audit == "cuda":
                same = (inp.contiguous().view(torch.int32) == prior[1].contiguous().view(torch.int32)).all()
                audits.append(same)
            stats.hits += 1
            return prior[2]
        return linear

    original = estimator.forward

    def wrapped(*args, **kwargs):
        nonlocal phase, pending
        branch = kwargs.get("dbcache_branch")
        time = args[3] if len(args) == 4 else None
        # Full-size model, native fixed-step positive/negative order and shared
        # inputs. Clear before any unexpected path, avoiding stale even on error.
        admissible = (active() and phase is None and type(branch) is int and branch in (0, 1)
                      and kwargs.get("infer") is True and kwargs.get("drop_text") is False
                      and kwargs.get("drop_audio_cond") is bool(branch)
                      and kwargs.get("use_grad_ckpt") is False
                      and kwargs.get("dbcache") is None and kwargs.get("static_cache") is not None
                      and kwargs.get("dt_base_bootstrap") is None and kwargs.get("dt_cache") is None
                      and time is not None and time.device == device
                      and time.dtype == torch.float32 and time.shape == (1,))
        key = (*args, kwargs.get("text0"), kwargs.get("static_cache"))
        paired = (pending is not None and len(key) == len(pending)
                  and all(x is y for x, y in zip(key, pending)))
        if not admissible or (branch == 1 and not paired):
            pending = None
            slots.clear()
            return original(*args, **kwargs)
        if branch == 0:
            pending = None
            slots.clear()
        phase = branch
        try:
            out = original(*args, **kwargs)
            if capture is not None:
                capture(branch, out[0])
            if branch == 0:
                pending = key
            else:
                stats.matched_steps += 1
            return out
        except BaseException:
            pending = None
            slots.clear()
            raise
        finally:
            phase = None
            if branch == 1:
                pending = None
                slots.clear()

    with ExitStack() as stack:
        for idx, m in enumerate(targets):
            stack.enter_context(patch.object(m, "forward", wrap_linear(idx, m)))
        stack.enter_context(patch.object(estimator, "forward", wrapped))
        try:
            yield stats
            if audit == "cuda" and (not audits or len(audits) != stats.hits
                                    or not torch.stack(audits).all().item()):
                raise ValueError("CFG projection input audit mismatch")
        finally:
            pending = None
            slots.clear()
