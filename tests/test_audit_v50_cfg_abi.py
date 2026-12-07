import unittest

from tools.audit_v50_cfg_abi import audit

MODELS = '''
class CFM:
    def inference(self):
        for j in range(n_timesteps):
            t_tensor = make_time(j)
            pos = self.estimator(x, prompt_x, x_lens, t_tensor, text0=mu,
                use_grad_ckpt=False, drop_audio_cond=False, drop_text=False,
                infer=True, static_cache=static_cache, dbcache=dbcache, dbcache_branch=0,
                **step_condition)
            if inference_cfg_rate > 0:
                neg = self.estimator(x, prompt_x, x_lens, t_tensor, text0=mu,
                    use_grad_ckpt=False, drop_audio_cond=True, drop_text=self.cfg_drop_text,
                    infer=True, static_cache=static_cache, dbcache=dbcache, dbcache_branch=1,
                    **step_condition)
class SynthesizerTrnV3:
    def __init__(self, version):
        dit = DiT(use_step_embedding=version not in {"v5dev","v5turbo"})
'''
V5 = '''
class CFMV5:
    def __init__(self):
        self.use_step_embedding = False
        self.cfg_drop_text = False
        self.noise_temperature = V5_TEMPERATURE
'''
DIT = '''
class DiT:
    def trunk(self, time):
        t = self.time_embed(time)
        return t
    def forward(self, x, t, residual):
        return self.head(x, t, residual)
    def head(self, x, t, residual):
        return self.norm_out(x,t)
'''
MODULES = '''
class DiTBlock:
    def forward(self, x, t):
        return self.attn_norm(x, emb=t)
class AdaLayerNormZero:
    def forward(self, x, emb):
        emb = self.linear(self.silu(emb))
        return x, emb
class AdaLayerNormZero_Final:
    def forward(self, x, emb):
        emb = self.linear(self.silu(emb))
        return x, emb
'''


class AuditTests(unittest.TestCase):
    def test_advisory_pass_does_not_enable(self):
        out = audit(MODELS,V5,DIT,MODULES)
        self.assertTrue(out["shared_timestep_binding"])
        self.assertFalse(out["enables_new_runtime"])

    def test_negative_pair_changes(self):
        for update in (
            MODELS.replace("neg = self.estimator(x, prompt_x, x_lens, t_tensor",
                           "neg = self.estimator(x, prompt_x, x_lens, t_tensor.clone()"),
            MODELS.replace("neg = self.estimator", "t_tensor.add_(1)\n                neg = self.estimator"),
            MODELS.replace("neg = self.estimator", "t_tensor[:] = 1\n                neg = self.estimator"),
            MODELS.replace("drop_audio_cond=True", "drop_audio_cond=False"),
            MODELS.replace("dbcache_branch=1", "dbcache_branch=0"),
            MODELS.replace('version not in {"v5dev","v5turbo"}', 'True'),
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                audit(update,V5,DIT,MODULES)

    def test_v5_time_or_layer_projection_changes(self):
        with self.assertRaises(ValueError):
            audit(MODELS,V5.replace("self.use_step_embedding = False","self.use_step_embedding = True"),DIT,MODULES)
        with self.assertRaises(ValueError):
            audit(MODELS,V5,DIT.replace("self.time_embed(time)","self.time_embed(time * 2)"),MODULES)
        with self.assertRaises(ValueError):
            audit(MODELS,V5,DIT,MODULES.replace("self.silu(emb)","self.silu(emb+x)"))


if __name__=="__main__":
    unittest.main()
