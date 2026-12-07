"""Produce a test-only, pinned-source copy of the CFM attention module.
Do not replace a live installation or infer CUDA exactness from CPU results.
"""
import argparse
import ast
import hashlib
from pathlib import Path

PINNED_SHA = '16caf2cd4c9150254f43d38647571bb610d46d6e01ffe3175384d1c0ffcd040d'
ORIGINAL = '            attn_mask = attn_mask.expand(batch_size, attn.heads, query.shape[-2], key.shape[-2])'
RESEARCH = '            # Test candidate: let SDPA broadcast [B,1,1,K]; keep all padding bits.'

def candidate_from(raw: bytes) -> bytes:
    if hashlib.sha256(raw).hexdigest() != PINNED_SHA:
        raise ValueError('Unknown source revision; audit before testing')
    text = raw.decode('utf-8')
    ast.parse(text)
    if text.count(ORIGINAL)!=1:
        raise ValueError('Ambiguous mask broadcast site')
    result=text.replace(ORIGINAL, RESEARCH,1)
    ast.parse(result)
    return result.encode('utf-8')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stock_module',type=Path)
    p.add_argument('candidate_module_copy',type=Path)
    a=p.parse_args()
    if a.stock_module.resolve()==a.candidate_module_copy.resolve():
        raise ValueError('Test output may not replace stock')
    data=candidate_from(a.stock_module.read_bytes())
    with a.candidate_module_copy.open('xb') as out:
        out.write(data)
    print(hashlib.sha256(data).hexdigest())

if __name__=='__main__': main()
