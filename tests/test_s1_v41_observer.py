import types
import unittest

import numpy as np

from tools.kaggle_s1_paired_v33 import SEOUL_PROFILE, STAGE_PROFILE, worker_command
from tools.s1_pilot_registry import validate
from tools.s1_v41_observer import LIMIT, aggregate, observe


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32)
    def detach(self):
        return self
    def clone(self):
        return Tensor(self.values.copy())
    def abs(self):
        return np.abs(self.values)
    def __itruediv__(self, val):
        self.values /= val
        return self
    def float(self):
        return self
    def cpu(self):
        return self
    def numpy(self):
        return self.values


class Dummy:
    def audio_postprocess(self, audio, sr, batch_index_list=None, speed_factor=1.,
                          split_bucket=True, fragment_interval=.3, super_sampling=False):
        f = audio[0][0].values
        if np.max(np.abs(f)) > 1:
            f /= np.max(np.abs(f))
        out = np.pad(np.rint(f*32767).astype(np.int16), (0, int(sr*fragment_interval)))
        return sr, out


def render(engine, scale=1., tamper=False):
    t = np.arange(96000)/48000
    fragment = Tensor(scale*np.where(t<1.75,.2*np.sin(2*np.pi*200*t),.001*np.sin(2*np.pi*11000*t)))
    sr, out = engine.audio_postprocess([[fragment]], 48000, None, 1., False, .3, False)
    if tamper:
        out[0] += 1
    return sr, out


class TestObserver(unittest.TestCase):
    def test_exact_native_return_and_scaled_control(self):
        engine=Dummy()
        records=[observe(engine, lambda: render(engine, 10 if i==0 else 1)) for i in range(LIMIT)]
        result=aggregate(records)
        self.assertEqual(result["peak_scaled_cases"],1)
        self.assertEqual(result["native_prefix_matches"],LIMIT)
        self.assertEqual(result["pad_exact_zero_samples_min"],9600)
        self.assertNotIn("audio_postprocess",vars(engine))
        self.assertNotIn("generated_samples",result)
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            aggregate(records[:-1])

    def test_native_mutation_rejected_and_method_restored(self):
        engine=Dummy()
        original=types.MethodType(Dummy.audio_postprocess,engine)
        engine.audio_postprocess=original
        with self.assertRaisesRegex(ValueError,"differs"):
            observe(engine,lambda: render(engine,tamper=True))
        self.assertIs(engine.audio_postprocess,original)

    def test_new_route_explicit_and_pinned(self):
        r=dict(profile=STAGE_PROFILE,code_sha="a"*40,source_kernel="pymood1/gpt-sovits-s1-next-46582762591")
        self.assertEqual(validate(r,"a"*40),(False,False))
        with self.assertRaises(ValueError):
            validate(r,"b"*40)
        self.assertIn("--stage-probe",worker_command(STAGE_PROFILE,"m","e","a"*40))
        self.assertNotIn("--stage-probe",worker_command(SEOUL_PROFILE,"m","e","a"*40))
