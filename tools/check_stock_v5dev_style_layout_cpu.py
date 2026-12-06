"""CPU-only controlled allocation-offset diagnostic for the v5dev style encoder."""
import argparse
import json
from pathlib import Path

import torch

from check_stock_v5dev_trained_reference_cpu import load_reference_only
from check_stock_v5dev_reference_discrepancy_cpu import compare


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("checkpoint",type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(7937)
    model,_,channels=load_reference_only(a.root.resolve(),a.checkpoint)
    with torch.no_grad():
        torch.randint(1024,(75,))
        torch.randint(60,(18,))
        x=torch.randn(1,channels,150).abs()[:,:704].reshape(-1).clone().view(1,704,150)
        mask=torch.ones(1,1,150)
        rng=torch.random.get_rng_state()
        zero_angle=model.ref_enc(x,mask)
        observations=[]
        for offset in (0,1,2,4,8,12,15,16,32,64,128):
            owner=torch.empty(x.numel()+offset)
            sample=owner[offset:].view(x.shape)
            sample.copy_(x)
            assert torch.equal(x,sample) and x.stride()==sample.stride()
            got=model.ref_enc(sample,mask)
            stats=compare((zero_angle,zero_angle),(got,got))["reference_features"]
            observations.append({"offset_elements":offset,"input_mod_64":sample.data_ptr()%64,
                                 "speaker_bit_mismatches":stats["bit_mismatches"],
                                 "speaker_finite_max_abs_delta":stats["finite_max_abs_delta"]})
        after=model.ref_enc(x,mask)
        self_check=compare((zero_angle,zero_angle),(after,after))["reference_features"]
        report={"torch":torch.__version__,"threads":torch.get_num_threads(),
                "mkldnn_enabled":torch.backends.mkldnn.enabled,
                "cpu_rng_unchanged":torch.equal(rng,torch.random.get_rng_state()),
                "direct_repeat_bit_mismatches":self_check["bit_mismatches"],
                "offset_sweep":observations}
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
