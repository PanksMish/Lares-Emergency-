"""Tune the commitment policy on the VALIDATION set only (the test set is not touched here).

    python scripts/tune_valid.py --n 3000

For every model in MODELS and every policy setting in the grid, decodes the first --n validation sentences and records
BLEU (SacreBLEU, lower-cased) and AL. DiG-SST (its own model + its own policy) is in the same grid as the reference.
Writes results/tune_valid.json and results/tune_valid.md, and results/selected.json: the LARES-based settings on the
validation Pareto frontier that beat the DiG-SST frontier at matched lag (or, if none does, the best ones), which
run_lares_d.py then evaluates once on the test set."""
import argparse, itertools, json, os, sys, time
import numpy as np, torch, sacrebleu
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
from lares import ext_models
ext_models.install()
import lares.model as M
from lares.data import Vocab, Corpus
from lares.lares_d import policy_decode, load_policy, detok, average_lagging

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/iwslt14.tokenized.de-en"); ap.add_argument("--n", type=int, default=3000)
ap.add_argument("--quick", action="store_true", help="small grid, for a first look")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
# model name -> (checkpoint, divergence policy)
MODELS = {"LARES": ("runs/lares_da.pt", "runs/pol_lares.pt"),
          "LARES_PF": ("runs/lares_pf.pt", "runs/pol_lares_pf.pt"),
          "DiGmodel": ("runs/dig_avg.pt", "runs/dig_policy.pt")}
K = [7, 9, 13, 17, 21] if not a.quick else [9, 17]
LAM = [0.05, 0.1, 0.2] if not a.quick else [0.1]
GRID = [("dig", l, 1, k) for l in LAM for k in K] + [("agree", None, n, k) for n in (1, 2) for k in K] \
     + [("hybrid", l, 1, k) for l in LAM for k in K]
os.makedirs("results", exist_ok=True)
path = "results/tune_valid.json"
res = json.load(open(path)) if os.path.exists(path) else {}

for name, (ckp, polp) in MODELS.items():
    if not os.path.exists(ckp):
        print("skip", name, "(no", ckp + ")"); continue
    ck = torch.load(ckp, map_location="cpu"); vocab = Vocab(ck["itos"])
    model = M.LARES(**ck["cfg"]); model.load_state_dict(ck["model"]); model.to(dev).eval()
    pol = load_policy(polp, dev) if os.path.exists(polp) else None
    valid = Corpus(a.data, "valid", vocab, limit=a.n)
    srcs = [valid.src[i] for i in range(len(valid.src))]
    refs = [detok(valid.tgt[i], ck["itos"]) for i in range(len(valid.tgt))]
    for mode, lam, n, k in GRID:
        key = f"{name}|{mode}|lam={lam}|n={n}|k={k}"
        if key in res or (mode != "agree" and pol is None):
            continue
        t0 = time.time()
        out, g, _ = policy_decode(model, pol, srcs, k=k, lam=lam or 0.0, mode=mode, agree_n=n)
        hyp = [detok(o, ck["itos"]) for o in out]
        bleu = sacrebleu.corpus_bleu(hyp, [refs]).score
        al = float(np.mean([average_lagging(g[i], len(srcs[i]), max(1, len(out[i]))) for i in range(len(srcs))]))
        res[key] = dict(model=name, mode=mode, lam=lam, n=n, k=k, bleu=bleu, al=al, sec=time.time() - t0)
        print(f"{key:45s} BLEU {bleu:5.2f}  AL {al:5.2f}  ({time.time() - t0:.0f}s)", flush=True)
        json.dump(res, open(path, "w"), indent=1)
    del model; torch.cuda.empty_cache()

# ------------------------------------------------------------------ frontier and selection
R = list(res.values())


def frontier(rows):
    rows = sorted(rows, key=lambda r: (r["al"], -r["bleu"])); f, best = [], -1
    for r in rows:
        if r["bleu"] > best:
            f.append(r); best = r["bleu"]
    return f


ref = frontier([r for r in R if r["model"] == "DiGmodel" and r["mode"] == "dig" and r["lam"] == 0.1])  # the DiG-SST baseline


def dig_at(al):
    if not ref:
        return None
    x = [r["al"] for r in ref]; y = [r["bleu"] for r in ref]
    return float(np.interp(al, x, y))       # flat beyond the measured range


ours = [r for r in R if r["model"] in ("LARES", "LARES_PF")]
for r in R:
    d = dig_at(r["al"]); r["vs_dig"] = None if d is None else r["bleu"] - d
fr = frontier(ours)
win = [r for r in fr if r["vs_dig"] is not None and r["vs_dig"] > 0 and ref and ref[0]["al"] <= r["al"] <= ref[-1]["al"] + 0.5]
pick = win if win else sorted(fr, key=lambda r: -(r["vs_dig"] or -99))[:4]
# keep at most 4, spread over lag; plus the best setting of each policy family for the ablation
pick = sorted(pick, key=lambda r: r["al"])
if len(pick) > 4:
    pick = [pick[int(round(i))] for i in np.linspace(0, len(pick) - 1, 4)]
abl = []
for name in ("LARES", "LARES_PF"):
    for mode in ("agree", "dig", "hybrid"):
        c = [r for r in R if r["model"] == name and r["mode"] == mode and r["vs_dig"] is not None]
        if c:
            abl.append(max(c, key=lambda r: r["vs_dig"]))
sel = {}
for r in pick + abl:
    tag = f"LD_{r['model']}_{r['mode']}_k{r['k']}" + (f"_l{r['lam']}" if r["lam"] else "") + (f"_n{r['n']}" if r["mode"] == "agree" else "")
    sel[tag] = r
json.dump(sel, open("results/selected.json", "w"), indent=1)

L = ["# Policy tuning on the validation set (first %d sentences)\n" % a.n,
     "BLEU (SacreBLEU, lower-cased) and token-level AL from this script; use only to compare rows of this table.",
     "vs DiG = BLEU minus the DiG-SST frontier interpolated at the same AL.\n",
     "| model | policy | lam | n | k | BLEU | AL | vs DiG |", "|---|---|---|---|---|---|---|---|"]
for r in sorted(R, key=lambda r: (r["model"], r["mode"], r["al"])):
    L.append(f"| {r['model']} | {r['mode']} | {r['lam'] or '-'} | {r['n']} | {r['k']} | {r['bleu']:.2f} | {r['al']:.2f} | "
             f"{'-' if r['vs_dig'] is None else '%+.2f' % r['vs_dig']} |")
L += ["", "## Selected for the test set", ""] + [f"- {t}: valid BLEU {r['bleu']:.2f} at AL {r['al']:.2f} ({'%+.2f' % r['vs_dig'] if r['vs_dig'] is not None else '-'} vs DiG)" for t, r in sel.items()]
L += ["", "Beats DiG-SST on validation at matched lag: " + ("YES (%d settings)" % len(win) if win else "NO")]
open("results/tune_valid.md", "w", encoding="utf8").write("\n".join(L) + "\n")
print("\n".join(L[-len(sel) - 3:]))
