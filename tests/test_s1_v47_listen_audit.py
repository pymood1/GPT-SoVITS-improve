import unittest
import tempfile
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from tools.s1_v47_listen_audit import RATE,PAIRS,ARMS,measure,run


class V47(unittest.TestCase):
    def setUp(self):
        t=np.arange(4*RATE)/RATE
        noise=.004*np.random.default_rng(71).normal(size=t.size)
        base=.23*np.sin(2*np.pi*180*t)*(t<2.2)+noise
        def pcm(x):return np.rint(x*32767).astype(np.int16)
        self.clean=pcm(base)
        self.line=pcm(base+.003*np.sin(2*np.pi*504*t))
        self.edges=pcm(base+.02*np.sin(2*np.pi*504*t)*((t<.18)|(t>3.82)))

    def test_line_and_edge(self):
        self.assertEqual(measure(self.clean)["line_windows"][504],(0,0))
        self.assertEqual(measure(self.edges)["line_windows"][504],(0,0))
        self.assertGreater(measure(self.line)["line_windows"][504][1],0)
        self.assertEqual(measure(self.line)["line_windows"][616],(0,0))
    def test_fixed_matched_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for r,t in PAIRS:
                for a in ARMS:
                    path=root/f"ref{r:02}-text{t:02}-{a}.wav"
                    wavfile.write(path,RATE,self.clean if a=="teacher" else self.line)
            data=run(root)
            self.assertEqual(data["actual_pairs"],8)
            self.assertEqual(data["persistent_line_presence"][504]["all"]["only_round14"],8)
            self.assertFalse(data["listening_performed"])
            path.unlink()
            with self.assertRaises(ValueError):run(root)
    def test_format(self):
        with self.assertRaises(ValueError):measure(self.clean.astype(np.float32))


if __name__=="__main__":
    unittest.main()
