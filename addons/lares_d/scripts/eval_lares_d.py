"""Evaluate a commitment policy with the unchanged scripts/evaluate.py (same metrics, AL and timing as every
other system in the paper).

    python scripts/eval_lares_d.py --name LD_x --ckpt runs/lares_pf.pt --mode waitk --k 13 \
        --policy runs/pol_lares_pf.pt --pmode hybrid --lam 0.1 --agree-n 1 [evaluate.py options]

--k is the lag bound. All other arguments are those of scripts/evaluate.py."""
import os, sys, runpy
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import torch
from lares import ext_models
ext_models.install()


def pop(flag, default=None):
    if flag in sys.argv:
        i = sys.argv.index(flag); v = sys.argv[i + 1]; del sys.argv[i:i + 2]; return v
    return default


pol_path, pmode = pop("--policy"), pop("--pmode", "hybrid")
lam, agree_n = float(pop("--lam", "0.1")), int(pop("--agree-n", "1"))
import lares.decode as D
from lares.lares_d import policy_decode, load_policy
_pol = {}


def waitk_as_policy(model, srcs, k=9, bs=128):
    dev = next(model.parameters()).device
    if pol_path and "p" not in _pol:
        _pol["p"] = load_policy(pol_path, dev)
    return policy_decode(model, _pol.get("p"), srcs, k=k, lam=lam, mode=pmode, agree_n=agree_n, bs=bs)


D.waitk_decode = waitk_as_policy
runpy.run_path(os.path.join(ROOT, "scripts", "evaluate.py"), run_name="__main__")
