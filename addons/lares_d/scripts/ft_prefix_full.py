"""Fine-tune an existing LARES checkpoint with DiG-SST-style prefix-to-full data (source prefix -> FULL target).

    python scripts/ft_prefix_full.py runs/lares_da.pt runs/lares_pf.pt [--epochs 8 --alpha 0.5 --lr 1e-4]

Keeps every key of the input checkpoint (cfg, vocabulary, classifier head ...) and replaces only the weights.
Keeps the epoch with the lowest full-sentence validation loss."""
import argparse, copy, os, random, sys, time
import torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from lares import ext_models
ext_models.install()
import lares.model as M
from lares.data import Vocab, Corpus, make_batches, PAD
from lares.ext_models import collate_prefix_full

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("out")
ap.add_argument("--data", default="data/iwslt14.tokenized.de-en")
ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--alpha", type=float, default=0.5)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--max-tokens", type=int, default=4096)
ap.add_argument("--smooth", type=float, default=0.1); ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
torch.manual_seed(a.seed); random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(a.ckpt, map_location="cpu")
vocab = Vocab(ck["itos"])
model = M.LARES(**ck["cfg"]); model.load_state_dict(ck["model"]); model.to(dev)
train, valid = Corpus(a.data, "train", vocab), Corpus(a.data, "valid", vocab, limit=1500)
opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.98), eps=1e-9)
use_amp = dev == "cuda"
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
V = None


def loss_on(S, TI, TO):
    global V
    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        lg = model.logits(model.decode(TI, model.encode(S), S))
    V = lg.shape[-1]
    return F.cross_entropy(lg.float().reshape(-1, V), TO.reshape(-1), ignore_index=PAD, label_smoothing=a.smooth)


@torch.no_grad()
def valid_nll():
    model.eval(); tot, n = 0.0, 0
    for b in make_batches(valid, a.max_tokens, shuffle=False):
        S, TI, TO, _ = collate_prefix_full(valid, b, alpha=1.0)
        S, TI, TO = S.to(dev), TI.to(dev), TO.to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            lg = model.logits(model.decode(TI, model.encode(S), S)).float()
        m = TO != PAD
        tot += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), TO.reshape(-1), ignore_index=PAD, reduction="sum").item()
        n += m.sum().item()
    model.train(); return tot / n


best = valid_nll(); best_state = copy.deepcopy(model.state_dict())
print(f"start valid_nll {best:.3f}", flush=True)
t0 = time.time(); step = 0
for ep in range(a.epochs):
    model.train()
    for b in make_batches(train, a.max_tokens, max_len=100, seed=a.seed + ep):
        S, TI, TO, _ = collate_prefix_full(train, b, alpha=a.alpha)
        loss = loss_on(S.to(dev), TI.to(dev), TO.to(dev))
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); step += 1
        if step % 200 == 0:
            print(f"ep {ep} step {step} loss {loss.item():.3f} min {(time.time() - t0) / 60:.1f}", flush=True)
    v = valid_nll()
    print(f"== epoch {ep} valid_nll {v:.3f}", flush=True)
    if v < best:
        best, best_state = v, copy.deepcopy(model.state_dict())
out = dict(ck); out["model"] = best_state
out["prefix_full_ft"] = dict(src=a.ckpt, epochs=a.epochs, alpha=a.alpha, lr=a.lr, valid_nll=best)
torch.save(out, a.out); print("saved", a.out, "valid_nll", round(best, 3))
