import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from tools.s1_v45_polarity_preflight import powers
from tools.s1_v46_output_probe import probe, panel_summary

SR=48000


class Array(np.ndarray):
    def __new__(cls,data):
        return np.asarray(data,dtype=np.float32).view(cls)
    def detach(self):return self
    def clone(self):return self.copy()
    def float(self):return self
    def cpu(self):return self
    def numpy(self):return np.asarray(self)
    def new_tensor(self,x):return Array(x)
    def copy_(self,x):
        self[:]=x
        return self


class Engine:
    def __init__(self, signal, transfer):
        self.orig=Array(signal[None,:])
        self.prompt_cache={"raw_audio":self.orig, "raw_sr":SR}
        self.configs=SimpleNamespace(version="v5dev")
        self.transfer=transfer
        self.calls=0
    def using_vocoder_synthesis(self):
        self.calls+=1
        x=self.prompt_cache["raw_audio"][0] if self.transfer else self.orig[0]
        return np.r_[np.rint(x*32767).astype(np.int16),np.zeros(14400,dtype=np.int16)],SR


def standin(x,sr):
    # Orthogonal clean-plus-marker positive-control stand-in, not native mel.
    p=powers(x,sr)
    result=np.zeros((18,1))
    for freq,i in ((504,12),(616,16)):
        result[i:i+2,0]=np.log10(max(p[freq][0],1.e-20))
    return result


class V46(unittest.TestCase):
    def run_fixture(self,transfer,fail=False):
        t=np.arange(2*SR)/SR
        x=.40*np.sin(2*np.pi*180*t)+.016*np.random.default_rng(51).normal(size=len(t))
        e=Engine(x,transfer)
        rng=[]
        def observe(engine,render,role,ops,*,expected=None,noise_seed=None):
            self.assertEqual(role,"base")
            self.assertIs(engine,e)
            self.assertEqual(expected,None if not rng else "paired")
            rng.append(noise_seed)
            return "paired",render(role)
        with patch("tools.s1_v46_output_probe._observe",observe):
            if fail:
                with self.assertRaisesRegex(ValueError,"positive control"):
                    probe(e, lambda _:e.using_vocoder_synthesis(), render_seed=81,
                          frontend=lambda x,s:np.zeros((18,1)), ops=object())
            else:
                row=probe(e, lambda _:e.using_vocoder_synthesis(), render_seed=81,frontend=standin,ops=object())
        self.assertIs(e.prompt_cache["raw_audio"],e.orig)
        self.assertNotIn("using_vocoder_synthesis",vars(e))
        self.assertEqual(len(set(rng)),1)
        self.assertEqual(e.calls,2 if fail else 6)
        if not fail:
            out=panel_summary([row]*4)
            self.assertEqual(out["output_joint_positive_cases"],4 if transfer else 0)
            self.assertIs(out["supports_specific_path_transfer"],transfer)
            self.assertEqual(out["selected_db"],-18)
    def test_routes_to_fixed_seoul_polarity_mode(self):
        from tools.kaggle_s1_paired_v33 import POLARITY_PROFILE, worker_command
        command=worker_command(POLARITY_PROFILE,"/private/meta","/private/result","a"*40)
        self.assertEqual(command[2:4],["-m","tools.s1_v39_worker"])
        self.assertEqual(command[-1],"--polarity-probe")
        self.assertNotIn("--tag-probe",command)
    def test_known_direct_transfer(self): self.run_fixture(True)
    def test_no_transfer(self): self.run_fixture(False)
    def test_failed_input_control_stops_before_marker_arms(self): self.run_fixture(True,True)


if __name__=="__main__":
    unittest.main()
