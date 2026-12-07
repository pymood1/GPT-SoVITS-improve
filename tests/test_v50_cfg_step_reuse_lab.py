import unittest

import torch
from torch import nn

from tools.v50_cfg_step_reuse_lab import _reuse_step, bitwise, reuse_cpu_step, reuse_t4_step


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1024, 1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm = Layer()


class NativeLike(nn.Module):
    d_embed = None
    depth = 22

    def __init__(self):
        super().__init__()
        self.transformer_blocks = nn.ModuleList(Block() for _ in range(22))
        self.norm_out = Layer()
        self.fail = False
        self.change_input = False

    def forward(self, x, prompt, lengths, t, **kw):
        if self.fail:
            raise ArithmeticError("fixture")
        key = t.view(1,1).expand(1,1024)
        if self.change_input and kw["dbcache_branch"] == 1:
            key = key + 1
        groups = [b.attn_norm.linear for b in self.transformer_blocks] + [self.norm_out.linear]
        return torch.cat([m(key) for m in groups], -1) + x, None, None


class ReuseTests(unittest.TestCase):
    def setUp(self):
        self.net = NativeLike().eval()
        self.x = torch.ones(1,1)
        self.t = torch.tensor([0.5])
        self.kw = dict(infer=True, drop_text=False, use_grad_ckpt=False, dbcache=None,
                       static_cache={}, text0=torch.ones(1))

    def f(self, branch, t=None, **kw):
        return self.net(self.x, self.x, self.x, self.t if t is None else t,
                        **(self.kw | dict(dbcache_branch=branch, drop_audio_cond=bool(branch)) | kw))[0]

    @torch.inference_mode()
    def test_only_consecutive_matched_pair_uses_all_projections(self):
        baseline = self.f(1)
        with reuse_cpu_step(self.net) as c:
            self.assertTrue(bitwise(baseline,self.f(1)))   # no positive yet
            self.f(0)
            self.assertTrue(bitwise(baseline,self.f(1)))   # correct pair
            self.f(1)                                     # spent pair
            self.f(0)
            self.f(1,t=self.t.clone())                    # wrong input object
            self.f(1)                                     # wrong order cleared pair
            self.assertEqual((c.hits,c.matched_steps,c.misses), (23,1,0))
        self.assertNotIn("forward",vars(self.net))
        self.assertNotIn("forward",vars(self.net.norm_out.linear))

    @torch.inference_mode()
    def test_projection_input_bit_difference_falls_back(self):
        self.net.change_input=True
        baseline=self.f(1)
        with reuse_cpu_step(self.net) as c:
            self.f(0)
            self.assertTrue(bitwise(baseline,self.f(1)))
            self.assertEqual((c.hits,c.misses), (0,23))

    @torch.inference_mode()
    def test_failure_clears_pending_and_restores(self):
        with reuse_cpu_step(self.net) as c:
            self.f(0)
            self.net.fail=True
            with self.assertRaises(ArithmeticError):
                self.f(1)
            self.net.fail=False
            self.f(1)
            self.assertEqual((c.hits,c.matched_steps),(0,0))
        self.assertNotIn("forward", vars(self.net))
        self.assertNotIn("forward", vars(self.net.norm_out.linear))

    @torch.inference_mode()
    def test_unexpected_conditions_clear(self):
        with reuse_cpu_step(self.net) as c:
            self.f(0)
            self.f(1, drop_text=True)
            self.f(1)
            self.assertEqual(c.hits,0)

    @torch.inference_mode()
    def test_replaced_weight_bypasses_only_that_slot(self):
        with reuse_cpu_step(self.net) as c:
            self.f(0)
            self.net.norm_out.linear.weight.add_(1.0)
            changed = self.f(1)
            self.assertEqual((c.hits,c.misses),(22,1))
        self.assertTrue(bitwise(changed,self.f(1)))

    @torch.inference_mode()
    def test_async_audit_flag_reduction_exercised_with_cpu_fixture(self):
        with _reuse_step(self.net, torch.device("cpu"), "cuda", None) as c:
            self.f(0)
            self.f(1)
            self.assertEqual(c.hits, 23)
        self.net.change_input = True
        with self.assertRaisesRegex(ValueError, "CFG projection input audit mismatch"):
            with _reuse_step(self.net, torch.device("cpu"), "cuda", None):
                self.f(0)
                self.f(1)
        self.assertNotIn("forward", vars(self.net))

    def test_t4_entry_rejects_unverified_device(self):
        from unittest.mock import patch
        with patch.object(torch.cuda, "device_count", return_value=0):
            with self.assertRaises(ValueError):
                reuse_t4_step(self.net, audit=True)

    def test_foreign_hook_rejected(self):
        with self.net.norm_out.linear.register_forward_hook(lambda *_:None):
            with self.assertRaises(ValueError), reuse_cpu_step(self.net):
                self.fail("Foreign hook should not run")


if __name__ == "__main__":
    unittest.main()
