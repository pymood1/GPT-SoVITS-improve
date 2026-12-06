"""CPU-only prototype adapter for native v5dev resident prompt data."""
from __future__ import annotations

import torch

from stock_v5dev_ref_memo_cpu import CPUReferenceMemo, _stamp


class CPUPromptReferenceMemo:
    """Prepare the same encoder inputs, without treating fresh views as new references.

    Not connected to TTS. Callers serialize access and clear on model reload.
    Same version-tracking and no-custom-hooks contract as CPUReferenceMemo.
    """

    def __init__(self):
        self._memo = CPUReferenceMemo()
        self._prepared = None

    @property
    def hits(self):
        return self._memo.hits

    def clear(self):
        self._prepared = None
        self._memo.clear()

    def get(self, model, cache, *, device="cpu", precision=torch.float32):
        source = cache["prompt_semantic"]
        phones = cache["phones"]
        spectrum = cache["refer_spec"][0]
        if isinstance(spectrum, tuple):
            spectrum = spectrum[0]

        def prepare():
            return (source.unsqueeze(0).unsqueeze(0).to(device),
                    torch.LongTensor(phones).unsqueeze(0).to(device),
                    spectrum.to(dtype=precision, device=device))

        if (torch.device(device).type != "cpu" or precision != torch.float32
                or source.device.type != "cpu" or spectrum.device.type != "cpu"
                or source.dtype != torch.long or source.ndim != 1
                or type(phones) not in (tuple, list) or not phones
                or any(type(n) is not int for n in phones)
                or model.version != "v5dev" or torch.is_grad_enabled()
                or torch.is_inference_mode_enabled() or torch.is_autocast_enabled("cpu")):
            self.clear()
            return model.decode_encp(*prepare())

        try:
            source_key = (_stamp(source), _stamp(spectrum), tuple(phones))
        except RuntimeError:
            self.clear()
            return model.decode_encp(*prepare())

        if self._prepared is None or self._prepared[0] != source_key:
            self.clear()
            self._prepared = (source_key, source, spectrum, prepare())
        return self._memo.get(model, *self._prepared[3])
