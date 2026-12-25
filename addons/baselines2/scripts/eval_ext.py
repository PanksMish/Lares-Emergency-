"""Evaluate an extra baseline with the unchanged scripts/evaluate.py.

All arguments are those of scripts/evaluate.py, plus, for DiG-SST:
    --dig-policy runs/dig_policy.pt  --dig-lambda 0.1   (use with --mode waitk --k K; K is the wait-k latency bound)
"""
import os, sys, runpy
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch
from lares import ext_models
ext_models.install()


def pop(flag, default=None):
    if flag in sys.argv:
        i = sys.argv.index(flag); v = sys.argv[i + 1]; del sys.argv[i:i + 2]; return v
    return default


policy_path, lam = pop("--dig-policy"), float(pop("--dig-lambda", "0.1"))
if policy_path:
    import lares.decode as D
    pk = torch.load(policy_path, map_location="cpu")
    pol = ext_models.DivergencePolicy(**pk["cfg"]); pol.load_state_dict(pk["policy"]); pol.eval()

    def waitk_as_dig(model, srcs, k=5, bs=128):
        dev = next(model.parameters()).device
        pol.to(dev)
        return ext_models.dig_decode(model, pol, srcs, k=k, lam=lam, bs=bs)
    D.waitk_decode = waitk_as_dig
runpy.run_path(os.path.join(ROOT, "scripts", "evaluate.py"), run_name="__main__")
