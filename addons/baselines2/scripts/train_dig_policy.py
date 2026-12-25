"""Train the DiG-SST divergence predictor on top of a frozen translation model.

Target, per target step j and a random source prefix X_<=t:  delta = 1 - cos( P(y_j | y_<j, X), P(y_j | y_<j, X_<=t) ),
both with the reference history. The predictor sees only the decoder states computed from the prefix.
    python scripts/train_dig_policy.py runs/dig_avg.pt runs/dig_policy.pt [--steps 4000]
"""
import argparse, os, sys, random, time
import numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lares import ext_models
ext_models.install()
import lares.model as M
from lares.data import Vocab, Corpus, make_batches, pad, PAD, BOS, EOS

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("out")
ap.add_argument("--data", default="data/iwslt14.tokenized.de-en")
ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--max-tokens", type=int, default=4096)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
torch.manual_seed(a.seed); random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(a.ckpt, map_location="cpu")
vocab = Vocab(ck["itos"])
model = M.LARES(**ck["cfg"]); model.load_state_dict(ck["model"]); model.to(dev).eval()
for p in model.parameters():
    p.requires_grad_(False)
pol = ext_models.DivergencePolicy(d=ck["cfg"]["d"]).to(dev)
opt = torch.optim.Adam(pol.parameters(), lr=a.lr)
train = Corpus(a.data, "train", vocab)
valid = Corpus(a.data, "valid", vocab, limit=600)


def batch_terms(corpus, ids):
    full, pref, ti, to = [], [], [], []
    for i in ids:
        x, y = corpus.src[i], corpus.tgt[i]
        full.append(np.append(x, EOS)); pref.append(x[:random.randint(1, max(1, len(x) - 1))])
        ti.append(np.concatenate([[BOS], y])); to.append(np.append(y, EOS))
    full, pref, ti, to = [pad(z).to(dev) for z in (full, pref, ti, to)]
    with torch.no_grad():
        pf = F.softmax(model.logits(model.decode(ti, model.encode(full), full)), -1)
        hp = model.decode(ti, model.encode(pref), pref)
        pp = F.softmax(model.logits(hp), -1)
        target = 1 - F.cosine_similarity(pf, pp, dim=-1)
    return hp, target, (to != PAD).float()


step, t0 = 0, time.time()
while step < a.steps:
    for b in make_batches(train, a.max_tokens, max_len=100, seed=a.seed + step):
        pol.train()
        h, tgt, m = batch_terms(train, b)
        loss = (((pol(h) - tgt) ** 2) * m).sum() / m.sum()
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        if step % 200 == 0:
            print(f"step {step} mse {loss.item():.4f} mean_target {(tgt * m).sum().item() / m.sum().item():.3f} "
                  f"min {(time.time() - t0) / 60:.1f}", flush=True)
        if step >= a.steps:
            break
pol.eval(); se, n = 0.0, 0
with torch.no_grad():
    for b in make_batches(valid, a.max_tokens, shuffle=False):
        h, tgt, m = batch_terms(valid, b)
        se += (((pol(h) - tgt) ** 2) * m).sum().item(); n += m.sum().item()
print(f"valid mse {se / n:.4f}", flush=True)
torch.save({"policy": pol.state_dict(), "cfg": pol.cfg, "translation_ckpt": a.ckpt, "steps": step, "valid_mse": se / n}, a.out)
print("saved", a.out)
