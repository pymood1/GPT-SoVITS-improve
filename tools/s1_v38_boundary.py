"""Isolate continuation from acoustic reference at the native v5 vocoder boundary."""
from contextlib import contextmanager
from dataclasses import dataclass

ROLES = ("base", "high")
CELLS = tuple(f"s1_{a}_s2_{b}" for b in ROLES for a in ROLES)


class TorchOps:
    def __init__(self):
        import torch
        self.t = torch

    def clone(self, x):
        return x.detach().clone()

    def check(self, tokens, phones):
        t = self.t
        if (not isinstance(tokens, t.Tensor) or not isinstance(phones, t.Tensor)
                or tokens.ndim != 3 or tuple(tokens.shape[:2]) != (1, 1)
                or phones.ndim != 2 or phones.size(0) != 1 or phones.numel() < 1
                or tokens.dtype != t.long or phones.dtype != t.long or tokens.device != phones.device
                or not 1 <= tokens.numel() <= 1500 or tokens.min().item() < 0 or tokens.max().item() >= 1024):
            raise ValueError("Unexpected native semantic or phone tensor contract")

    def equal(self, a, b):
        return self.t.equal(a, b)

    def like(self, source, current):
        return source.to(device=current.device, dtype=current.dtype).detach().clone()

    def frames(self, tokens):
        return int(tokens.shape[-1])

    @contextmanager
    def noise(self, seed, tokens):
        t = self.t
        devices = [] if tokens.device.type == "cpu" else [tokens.device]
        # Preserve the S1 sampler's RNG state and only seed CFM's execution scope.
        with t.random.fork_rng(devices=devices):
            t.random.default_generator.manual_seed(seed)
            if devices:
                with t.cuda.device(devices[0]):
                    t.cuda.manual_seed(seed)
            yield


@dataclass
class Capture:
    tokens: object
    phones: object
    args: tuple
    kwargs: dict


@contextmanager
def _swap_method(engine, replacement):
    key = "using_vocoder_synthesis"
    namespace = vars(engine)
    stored = namespace.get(key)
    overridden = key in namespace
    original = getattr(engine, key)
    setattr(engine, key, replacement(original))
    try:
        yield
    finally:
        if overridden:
            setattr(engine, key, stored)
        else:
            delattr(engine, key)


def _observe(engine, render, role, ops, *, expected=None, replacement=None, noise_seed=None):
    observed = []

    def intercept(original):
        def wrapper(semantic_tokens, phones, *args, **kwargs):
            if observed:
                raise ValueError("Expected exactly one native vocoder call")
            ops.check(semantic_tokens, phones)
            cap = Capture(ops.clone(semantic_tokens), ops.clone(phones), args, dict(kwargs))
            observed.append(cap)
            if expected is not None:
                if not ops.equal(cap.tokens, expected.tokens):
                    raise ValueError("Native S1 tokens changed during replay")
                if (not ops.equal(cap.phones, expected.phones) or cap.args != expected.args
                        or cap.kwargs != expected.kwargs):
                    raise ValueError("Native S2 settings changed during replay")
            tokens = semantic_tokens if replacement is None else ops.like(replacement, semantic_tokens)
            ops.check(tokens, phones)
            if noise_seed is None:
                return original(tokens, phones, *args, **kwargs)
            with ops.noise(noise_seed, tokens):
                return original(tokens, phones, *args, **kwargs)
        return wrapper

    with _swap_method(engine, intercept):
        sr, wave = render(role)
    if len(observed) != 1:
        raise ValueError("Expected exactly one native vocoder call")
    x = memoryview(wave)
    if (int(sr) != 48000 or x.ndim != 1 or x.format != "h" or not x.shape[0]
            or not any(x.cast("B"))):
        raise ValueError("Unexpected native PCM output")
    return observed[0], (wave[:].copy() if hasattr(wave, "copy") else wave[:], int(sr))


def run_factorial(engine, render, *, render_seed, ops=None):
    """Pass through both originals; PCM-verify unchanged replays; then match the CFM seed.

    Each render callback must run the actual engine for the named S2 reference
    using the original native S1 request and the same original S1 seed.
    """
    if type(render_seed) is not int or not 0 <= render_seed < 2**32:
        raise ValueError("Invalid pinned render seed")
    ops = TorchOps() if ops is None else ops
    traces, originals = {}, {}
    for role in ROLES:
        traces[role], originals[role] = _observe(engine, render, role, ops)
    if (not ops.equal(traces["base"].phones, traces["high"].phones)
            or traces["base"].args != traces["high"].args
            or traces["base"].kwargs != traces["high"].kwargs):
        raise ValueError("Target phones or synthesis settings differ between references")
    for role in ROLES:
        _, test = _observe(engine, render, role, ops, expected=traces[role],
                             replacement=traces[role].tokens)
        if test[1] != originals[role][1] or memoryview(test[0]).tobytes() != memoryview(originals[role][0]).tobytes():
            raise ValueError("Native uncrossed replay did not preserve exact PCM")
    cells = {}
    noise_seed = (0x291938 + render_seed) % (2**32)
    for ref in ROLES:
        for source in ROLES:
            _, cells[f"s1_{source}_s2_{ref}"] = _observe(
                engine, render, ref, ops, expected=traces[ref], replacement=traces[source].tokens,
                noise_seed=noise_seed)
    return cells, dict(uncrossed_pcm_exact=True, cfm_seed=noise_seed,
                       token_frames={r: ops.frames(traces[r].tokens) for r in ROLES})
