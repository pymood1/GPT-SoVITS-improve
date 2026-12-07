from contextlib import contextmanager
import unittest

from array import array
from random import Random

from tools.s1_v38_boundary import run_factorial


class Ops:
    def __init__(self):
        self.rng = Random(123)
    def clone(self, x):
        return tuple(x)
    def check(self, tokens, phones):
        if not tokens or not phones:
            raise ValueError("bad arrays")
    def equal(self, x, y):
        return x == y
    def like(self, source, current):
        return tuple(source)
    def frames(self, x):
        return len(x)
    @contextmanager
    def noise(self, seed, tokens):
        state = self.rng
        self.rng = Random(seed)
        try:
            yield
        finally:
            self.rng = state


class Engine:
    def __init__(self, ops):
        self.ops = ops
        self.calls = []
        self.drift = False
        self.bypass = False

    def using_vocoder_synthesis(self, tokens, phones, *, sample_steps):
        n = self.ops.rng.randrange(1000)
        self.calls.append((self.ref, list(tokens), list(phones), n, sample_steps))
        return array("h", [self.ref, sum(tokens), n, sample_steps])

    def render(self, ref):
        self.ref = {"base": 0, "high": 1}[ref]
        self.ops.rng = Random(55+self.ref)
        if self.bypass:
            return 48000, array("h", [1]*4)
        tokens = (1,2) if self.ref == 0 else (3,4,5)
        if self.drift and len(self.calls) >= 2:
            tokens = tuple(t+1 for t in tokens)
        return 48000, self.using_vocoder_synthesis(tokens, (9, 10), sample_steps=32)


class Boundary(unittest.TestCase):
    def test_four_cells_isolate_tokens_from_reference_and_restore_method(self):
        o = Ops()
        e = Engine(o)
        wav, info = run_factorial(e, e.render, render_seed=100, ops=o)
        self.assertNotIn("using_vocoder_synthesis", e.__dict__)
        self.assertEqual(info["uncrossed_pcm_exact"], True)
        self.assertEqual(info["token_frames"], {"base": 2, "high": 3})
        self.assertEqual(set(wav), {"s1_base_s2_base", "s1_high_s2_base", "s1_base_s2_high", "s1_high_s2_high"})
        for label,(audio,sr) in wav.items():
            self.assertEqual(sr,48000)
            self.assertEqual(audio[0], 0 if label.endswith("base") else 1)
            self.assertEqual(audio[1], 3 if label.startswith("s1_base") else 12)
        self.assertEqual(len({v[2] for v,_ in wav.values()}), 1)
        self.assertEqual(len(e.calls), 8)

    def test_sampler_drift_keeps_all_cells_unscored(self):
        o = Ops()
        e = Engine(o)
        e.drift = True
        with self.assertRaisesRegex(ValueError, "Native S1 tokens changed"):
            run_factorial(e,e.render,render_seed=100,ops=o)
        self.assertNotIn("using_vocoder_synthesis", e.__dict__)

    def test_missing_hook_is_not_silently_accepted(self):
        o = Ops()
        e = Engine(o)
        e.bypass = True
        with self.assertRaisesRegex(ValueError, "exactly one"):
            run_factorial(e,e.render,render_seed=100,ops=o)

    def test_replay_rejects_nonidentical_pcm_and_restores_instance_override(self):
        o = Ops()
        e = Engine(o)
        original = e.using_vocoder_synthesis
        def changing(*a, **kw):
            result = original(*a, **kw)
            result[2] += len(e.calls)
            return result
        e.using_vocoder_synthesis = changing
        with self.assertRaisesRegex(ValueError, "PCM"):
            run_factorial(e,e.render,render_seed=100,ops=o)
        self.assertIs(e.using_vocoder_synthesis, changing)

    def test_torch_rng_and_tensor_contract_on_cpu(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed on this local executor")
        from tools.s1_v38_boundary import TorchOps
        op = TorchOps()
        x = torch.tensor([[[43,110,431]]], dtype=torch.long)
        y = torch.tensor([[7,8,9,10]], dtype=torch.long)
        op.check(x,y)
        with self.assertRaises(ValueError):
            op.check(x+1024,y)
        with self.assertRaises(ValueError):
            op.check(x.float(),y)
        self.assertTrue(op.equal(x,op.like(x,x)))
        before = torch.get_rng_state().clone()
        with op.noise(20261204,x):
            one = torch.rand(24)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        with op.noise(20261204,x):
            two = torch.rand(24)
        self.assertTrue(torch.equal(one,two))
