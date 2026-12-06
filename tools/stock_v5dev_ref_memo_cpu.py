"""Research-only S2 reference memoization prototype. Not wired into TTS."""
from __future__ import annotations

import torch


def _stamp(tensor):
    return (id(tensor), tensor._version, str(tensor.device), tensor.dtype,
            tuple(tensor.shape), tuple(tensor.stride()), tensor.storage_offset())


class CPUReferenceMemo:
    """Single-entry, CPU-only, ordinary version-tracked frozen-model contract.

    Caller serializes access, forbids .data/storage/NumPy writes and arbitrary
    hooks or monkeypatching, and recreates/clears this object at model reload.
    Ordinary versioned in-place parameter, input and buffer updates miss.
    """

    def __init__(self):
        self._entry = None
        self.hits = 0

    def clear(self):
        self._entry = None

    def _key(self, model, codes, phones, spec):
        from module.exact_ref_mel_cache import exact_context

        if not all(x.device.type == "cpu" for x in (codes, phones, spec)):
            return None
        if (model.version != "v5dev" or spec.dtype != torch.float32 or
                codes.dtype != torch.long or phones.dtype != torch.long):
            return None
        context = exact_context(torch, spec.device)
        if context is None or torch.is_inference_mode_enabled():
            return None
        context += (torch.backends.mkldnn.enabled, torch.backends.mkldnn.deterministic)
        roots = (model.ref_enc, model.quantizer, model.enc_p, model.bridge, model.wns1)
        children = tuple(tuple(root.modules()) for root in roots)
        if model.training or any(child.training for group in children for child in group):
            return None
        weights = tuple(tuple(root.parameters()) + tuple(root.buffers()) for root in roots)
        flat = tuple(x for group in weights for x in group)
        if any(x.device.type != "cpu" or (x.is_floating_point() and x.dtype != torch.float32) for x in flat):
            return None
        try:
            stamp = tuple(_stamp(tensor) for tensor in (codes, phones, spec, *flat))
        except RuntimeError:  # inference-mode tensors lack version counters
            return None
        # Retain active tensors and modules to prevent identity recycling.
        keep = (model, codes, phones, spec, children, weights)
        signature = (id(model), model.version, model.semantic_frame_rate, context,
                     tuple(tuple(id(child) for child in group) for group in children), stamp)
        return signature, keep

    def get(self, model, codes, phones, spec):
        def compute():
            return model.decode_encp(codes, phones, spec)

        key = self._key(model, codes, phones, spec)
        if key is None:
            self.clear()
            return compute()
        if self._entry is not None and self._entry[0] == key[0]:
            self.hits += 1
            return tuple(value.clone() for value in self._entry[2])
        self.clear()
        pair = compute()
        after = self._key(model, codes, phones, spec)
        if after is not None and after[0] == key[0]:
            self._entry = (key[0], key[1], tuple(value.detach().clone() for value in pair))
        return pair
