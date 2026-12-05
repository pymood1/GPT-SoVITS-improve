import ast
from pathlib import Path
from types import SimpleNamespace
import os
import unittest
from unittest.mock import patch

import torch
import torchaudio
from GPT_SoVITS.module.exact_ref_mel_cache import ExactRefMelCache, exact_context
from GPT_SoVITS.module.mel_processing import mel_spectrogram_torch

ROOT = Path(__file__).resolve().parents[1]


class TestExactReferenceCache(unittest.TestCase):
    def build(self, waveform, sr):
        tree = ast.parse((ROOT/"GPT_SoVITS/TTS_infer_pack/TTS.py").read_text(encoding="utf-8"))
        tts = next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=="TTS")
        method = next(n for n in tts.body if isinstance(n,ast.FunctionDef) and n.name=="_reference_mel")
        constants = {"spec_min","spec_max","resample_transform_dict","mel_fn","mel_fn_v4"}
        functions = {"resample","norm_spec"}
        def keep(node):
            return (isinstance(node,ast.FunctionDef) and node.name in functions
                   or isinstance(node,ast.Assign) and len(node.targets)==1
                   and isinstance(node.targets[0],ast.Name) and node.targets[0].id in constants)
        ctx = dict(torch=torch,torchaudio=torchaudio,ExactRefMelCache=ExactRefMelCache,
                   exact_context=exact_context,mel_spectrogram_torch=mel_spectrogram_torch,os=os)
        exec(compile(ast.Module(body=[n for n in tree.body if keep(n)]+[method],type_ignores=[]),
                     "<isolated original reference frontend>","exec"),ctx)
        native = ctx["mel_fn_v4"]
        calls = [0]
        def observe(x):
            calls[0] += 1
            return native(x)
        ctx["mel_fn_v4"]=observe
        engine=SimpleNamespace(precision=torch.float32,configs=SimpleNamespace(device="cpu",version="v5dev"),
                               prompt_cache={"raw_audio":waveform,"raw_sr":sr})
        return engine,lambda:ctx["_reference_mel"](engine),calls

    def test_native_mono_stereo_exact_and_invalidation(self):
        for sr,channels in ((48000,2),(32000,1)):
            x=torch.rand((channels,sr),generator=torch.Generator().manual_seed(51))*.4-.2
            engine, run, calls=self.build(x,sr)
            with torch.no_grad():
                with patch.dict(os.environ,{"GSV_EXACT_REF_MEL_CACHE":"0"}):
                    baseline=run()
                with patch.dict(os.environ,{"GSV_EXACT_REF_MEL_CACHE":"1"}):
                    state=torch.random.get_rng_state()
                    snapshot=run()
                    self.assertTrue(torch.equal(baseline,snapshot))
                    snapshot.fill_(-999)
                    self.assertTrue(torch.equal(baseline,run()))
                    self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
                    self.assertEqual(calls[0],2)
                    self.assertEqual(engine._exact_ref_mel.hits,1)
                    x.mul_(.5)
                    self.assertFalse(torch.equal(baseline,run()))
                    engine.prompt_cache["raw_audio"]=x.clone()
                    run()
                    engine.prompt_cache["raw_sr"]=16000
                    run()
                    self.assertEqual(calls[0],5)

    def test_disallowed_tensor_and_context(self):
        with torch.inference_mode():
            x=torch.zeros(1,10)
            cache=ExactRefMelCache()
            for _ in range(2):
                self.assertIs(cache.get(x,("a",),lambda:x),x)
            self.assertEqual(cache.hits,0)
        with torch.no_grad(),torch.autocast("cpu"):
            self.assertIsNone(exact_context(torch,"cpu"))


if __name__=="__main__":
    unittest.main()
