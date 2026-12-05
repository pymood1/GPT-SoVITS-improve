import numpy as np
from numpy.testing import assert_allclose
from tools.s1_v45_polarity_preflight import choose_dose, polarity_pair, powers, contrast
from tools.s1_v43_reference_tag import TAGS
sr=32000
t=np.arange(2*sr)/sr
nodes={504:[0],616:[1]}
def stand_in(y, rate):
    p=powers(y,rate)
    return np.log10(np.maximum([p[k][0:1] for k in TAGS],1.e-20))
x=.35*np.sin(2*np.pi*180*t)+.012*np.random.default_rng(11).standard_normal(t.size)
staged=x+.026*(np.sin(2*np.pi*504*t)+np.sin(2*np.pi*616*t))
cases=lambda y:[(y,sr)]*4
assert choose_dose(cases(x),stand_in,nodes)["selected_db"]==-24
p=choose_dose(cases(staged),stand_in,nodes)
print("phase interference fixture", p)
assert p["selected_db"]==-21
hard=x+.055*(np.sin(2*np.pi*504*t)+np.sin(2*np.pi*616*t))
assert choose_dose(cases(hard),stand_in,nodes)["selected_db"] is None
assert choose_dose(cases(x),lambda y,r:np.zeros((2,1)),nodes)["selected_db"] is None
clipped=.9999*np.sin(2*np.pi*180*t)
assert polarity_pair(clipped,sr,504,-24) is None
a,b=polarity_pair(staged,sr,504,-24)
assert_allclose((a+b)/2,staged,atol=1e-14)
assert contrast(powers(a,sr)[504],powers(staged,sr)[504])>3
assert contrast(powers(b,sr)[504],powers(staged,sr)[504])<0
print("first dose/minimal stronger dose/failed bound/frozen frontend/clipping/interference tests pass")
