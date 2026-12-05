"""Single-reference, exact memoization for deterministic reference preprocessing."""
from __future__ import annotations


def exact_context(torch, device):
    dev = torch.device(device)
    if dev.type not in ("cpu", "cuda") or torch.is_grad_enabled():
        return None
    # Don't share outputs across autocast modes or CUDA streams.
    try:
        autocast = torch.is_autocast_enabled(dev.type)
    except TypeError:  # Older supported torch: use the device-specific accessor.
        autocast = (torch.is_autocast_cpu_enabled() if dev.type == "cpu"
                    else torch.is_autocast_enabled())
    if autocast:
        return None
    stream = torch.cuda.current_stream(dev) if dev.type == "cuda" else None
    return (str(stream.device) if stream is not None else str(dev),
            stream.cuda_stream if stream is not None else None,
            torch.get_float32_matmul_precision(),
            torch.backends.cuda.matmul.allow_tf32 if stream is not None else None,
            torch.backends.cudnn.allow_tf32 if stream is not None else None,
            torch.are_deterministic_algorithms_enabled(), torch.is_inference_mode_enabled(),
            torch.backends.cudnn.benchmark if stream is not None else torch.get_num_threads(),
            torch.backends.cudnn.deterministic if stream is not None else None)


class ExactRefMelCache:
    def __init__(self):
        self._entry = None
        self.hits = 0

    def get(self, raw, key, compute):
        try:
            version = raw._version
        except RuntimeError:  # Inference tensors are not mutation-versioned.
            return compute()
        entry = self._entry
        if entry is not None and entry[0] is raw and entry[1:3] == (version, key):
            self.hits += 1
            # The sampler receives an independent tensor, even if a caller mutates it.
            return entry[3].clone()
        value = compute()
        self._entry = (raw, version, key, value.detach().clone())
        return value
