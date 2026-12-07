from contextlib import nullcontext
from types import SimpleNamespace
import unittest

import numpy as np

from tools.s1_v43_native_tag import panel_summary, probe
from tools.s1_v43_reference_tag import TAGS


class Array:
    def __init__(self, raw):
        self.raw=np.asarray(raw)
    @property
    def ndim(self):
        return self.raw.ndim
    @property
    def shape(self):
        return self.raw.shape
    def __getitem__(self,k):
        return Array(self.raw[k])
    def detach(self):
        return self
    def clone(self):
        return Array(self.raw.copy())
    def float(self):
        return self
    def cpu(self):
        return self
    def numpy(self):
        return self.raw
    def copy_(self,x):
        self.raw[...] = x.raw
    def new_tensor(self,x):
        return Array(np.asarray(x,dtype=self.raw.dtype))


class Ops:
    def check(self,tokens,phones):
        pass
    def clone(self,x):
        return x.copy()
    def equal(self,a,b):
        return np.array_equal(a,b)
    def noise(self,seed,tokens):
        return nullcontext()


class Dummy:
    def __init__(self):
        t=np.arange(96000)/48000
        x=.15*np.sin(2*np.pi*180*t)+.003*np.random.default_rng(42).normal(size=len(t))
        self.prompt_cache={"raw_audio":Array(x[None,:].astype(np.float32)),"raw_sr":48000}
        self.configs=SimpleNamespace(version="v5dev")

    def using_vocoder_synthesis(self,tokens,phones):
        return self.prompt_cache["raw_audio"].raw[0]

    def render(self,role):
        x=self.using_vocoder_synthesis(np.array([1,2]),np.array([3,4]))
        return 48000,np.pad(np.rint(x*32767).astype(np.int16),(0,14400))


class TestNative(unittest.TestCase):
    def test_sham_exact_and_perturbation_at_boundary(self):
        e=Dummy()
        orig=e.prompt_cache["raw_audio"]
        result=probe(e,e.render,render_seed=13,ops=Ops())
        self.assertIs(e.prompt_cache["raw_audio"],orig)
        self.assertNotIn("using_vocoder_synthesis",e.__dict__)
        for tag in TAGS:
            self.assertGreater(result["output"][tag]["own_vs_wrong"],20.)
            self.assertGreater(result["input"][tag]["own_vs_wrong"],20.)
        s=panel_summary([result]*4)
        self.assertEqual(s["exact_sham_cases"],4)
        self.assertTrue(s["supports_specific_path_transfer"])
        with self.assertRaises(ValueError):
            panel_summary([result]*3)

    def test_cache_restored_when_failed(self):
        e=Dummy()
        orig=e.prompt_cache["raw_audio"]
        calls=0
        def render(role):
            nonlocal calls
            calls+=1
            sr,pcm=e.render(role)
            if calls==2:
                pcm[0]+=1
            return sr,pcm
        with self.assertRaisesRegex(ValueError,"no-op"):
            probe(e,render,render_seed=13,ops=Ops())
        self.assertIs(e.prompt_cache["raw_audio"],orig)
        self.assertNotIn("using_vocoder_synthesis",e.__dict__)
