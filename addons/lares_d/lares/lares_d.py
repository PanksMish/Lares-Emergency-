"""LARES-D: agreement-or-divergence commitment for streaming translation (add-on; changes no existing file).

At every step the model translates the source read so far (greedy, re-encoding the prefix) and proposes the next
target token. The token is WRITTEN when any of these holds, otherwise one more source token is READ:
  * the source is complete;
  * lag bound:   source tokens read >= k + tokens written          (as in wait-k / DiG-SST);
  * divergence:  a learned predictor says the token is unlikely to change with more source (delta < lam);
  * agreement:   the same token was proposed after each of the last n reads (local agreement, LARES's rule).
mode = "dig"    : divergence + bound              (DiG-SST policy)
mode = "agree"  : agreement + bound               (LARES's agreement rule, token level, 1-token reads)
mode = "hybrid" : agreement OR divergence + bound (LARES-D)
Committed tokens are never revised.
"""
import time
import numpy as np
import torch
from lares.data import PAD, BOS, EOS, pad


@torch.no_grad()
def policy_decode(model, policy, srcs, k=9, lam=0.1, mode="hybrid", agree_n=1, bs=128, max_a=1.3, max_b=10):
    """Returns tokens, g (source tokens read when each target token was written), events [(seen, n_new, seconds)]
    -- the same output as ext_models.dig_decode, so scripts/evaluate.py can score and time it."""
    assert mode in ("dig", "agree", "hybrid")
    use_div, use_agree = mode in ("dig", "hybrid"), mode in ("agree", "hybrid")
    if use_div and policy is None:
        raise ValueError("mode %s needs a divergence policy" % mode)
    dev = next(model.parameters()).device
    N = len(srcs)
    out = [[] for _ in range(N)]; g = [[] for _ in range(N)]; events = [[] for _ in range(N)]
    order = sorted(range(N), key=lambda i: len(srcs[i]))
    for b in range(0, N, bs):
        ids = order[b:b + bs]
        read = {i: min(1, len(srcs[i])) for i in ids}
        pend = {i: 0.0 for i in ids}
        hist = {i: [] for i in ids}          # proposals for the current target position, one per read
        active = list(ids)
        while active:
            t0 = time.perf_counter()
            src = pad([list(srcs[i][:read[i]]) + ([EOS] if read[i] >= len(srcs[i]) else []) for i in active]).to(dev)
            ti = pad([[BOS] + out[i] for i in active]).to(dev)
            mem = model.encode(src)
            h = model.decode(ti, mem, src)
            last = (ti != PAD).sum(1) - 1
            ar = torch.arange(len(active), device=dev)
            tok = model.logits(h[ar, last]).argmax(-1).tolist()
            div = policy(h)[ar, last].tolist() if use_div else [1.0] * len(active)
            dt = (time.perf_counter() - t0) / len(active)
            nxt = []
            for j, i in enumerate(active):
                n, t = len(srcs[i]), len(out[i])
                full = read[i] >= n
                hs = hist[i] + [tok[j]]
                agreed = use_agree and len(hs) > agree_n and all(x == tok[j] for x in hs[-(agree_n + 1):])
                write = full or read[i] >= min(k + t, n) or (use_div and div[j] < lam) or agreed
                if write and tok[j] == EOS and not full:
                    write = False                                    # never stop before the source is complete
                pend[i] += dt
                if write:
                    if tok[j] == EOS or t >= int(n * max_a + max_b):
                        events[i].append((read[i], 0, pend[i])); continue
                    out[i].append(tok[j]); g[i].append(read[i])
                    events[i].append((read[i], 1, pend[i])); pend[i] = 0.0
                    hist[i] = []
                else:
                    hist[i] = hs
                    read[i] += 1
                nxt.append(i)
            active = nxt
    return out, g, events


def load_policy(path, dev):
    from lares.ext_models import DivergencePolicy
    pk = torch.load(path, map_location="cpu")
    pol = DivergencePolicy(**pk["cfg"]); pol.load_state_dict(pk["policy"]); pol.to(dev).eval()
    return pol


# ------------------------------------------------------------------ light scoring used only for tuning on valid
def detok(ids, itos):
    s = " ".join(itos[t] for t in ids if t not in (PAD, BOS, EOS))
    return s.replace("@@ ", "").replace("@@", "").lower()


def average_lagging(g, src_len, tgt_len):
    """AL (Ma et al., 2019) in source tokens, token-level; used only to rank configurations on valid."""
    if not g or src_len == 0:
        return 0.0
    gamma = tgt_len / src_len
    tau = next((i + 1 for i, x in enumerate(g) if x >= src_len), len(g))
    return float(np.mean([g[i] - i / gamma for i in range(tau)]))
