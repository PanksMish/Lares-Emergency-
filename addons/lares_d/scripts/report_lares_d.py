"""Test-set report for LARES-D against DiG-SST and the other systems: LARES_D_RESULTS.md, results/lares_d_values.json,
figures/fig_lares_d.(pdf|png), lares_d_results.zip."""
import glob, json, os, sys, zipfile
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, ROOT)
from lares import ext_models
ext_models.install()
from lares.metrics import quality, bleu_stats, bootstrap

load = lambda d: {os.path.basename(f)[:-5]: json.load(open(f, encoding="utf8")) for f in sorted(glob.glob(f"{d}/*.json"))}
R, TM = load("results/sys"), load("results/timing_all")
COMET = json.load(open("results/comet.json", encoding="utf8")) if os.path.exists("results/comet.json") else {}
SEL = json.load(open("results/selected.json")) if os.path.exists("results/selected.json") else {}
DIGK = sorted([k for k in R if k.startswith("DiG_")], key=lambda k: (len(k), k))
BASE = ["WaitK3", "STACL"] + DIGK + ["LARES", "LARES_conf"]
NEW = sorted([k for k in R if k.startswith("LD_")], key=lambda k: k) + [k for k in ("LARES_PF_stream", "LARES_PF_conf") if k in R]
KEYS = [k for k in BASE + NEW if k in R]
common = sorted(set.intersection(*[set(R[k]["main"]) for k in KEYS]))
mean = lambda x: float(np.mean([v for v in x if v is not None])) if any(v is not None for v in x) else None
S, st = {}, {}
for k in KEYS:
    r = R[k]; pos = {i: j for j, i in enumerate(r["ids"])}; j = [pos[i] for i in common]
    h, ref = [r["hyp"][i] for i in j], [r["ref"][i] for i in j]
    q = {kk: float(v) for kk, v in quality(h, ref).items() if isinstance(v, (int, float))}
    st[k] = bleu_stats(h, ref)
    q["AL"], q["AP"] = mean([r["AL"][i] for i in j]), mean([r["AP"][i] for i in j])
    t = TM.get(k)
    q["lat"] = mean(t["latency_ms"]) if t and t.get("latency_ms") else None
    q["alca"] = mean(t["AL_CA_ms"]) if t and t.get("AL_CA_ms") else None
    q["COMET"] = COMET.get(k, {}).get("COMET")
    S[k] = q
bs = bootstrap(st)
for k in S:
    S[k]["ci"] = [float(x) for x in np.percentile(bs[k], [2.5, 97.5])]
# DiG-SST frontier over every evaluated setting (all k and lambda): the best DiG-SST BLEU at each lag
DIG, best = [], -1.0
for k in sorted([k for k in S if k.startswith("DiG_")], key=lambda k: (S[k]["AL"], -S[k]["BLEU"])):
    if S[k]["BLEU"] > best:
        DIG.append(k); best = S[k]["BLEU"]
dx, dy = [S[k]["AL"] for k in DIG], [S[k]["BLEU"] for k in DIG]
for k in S:
    q = S[k]
    inside = bool(DIG) and dx[0] <= q["AL"] <= dx[-1]
    q["dig_at_al"] = float(np.interp(q["AL"], dx, dy)) if inside else None      # no extrapolation
    q["vs_dig"] = None if q["dig_at_al"] is None else q["BLEU"] - q["dig_at_al"]
    # paired bootstrap against the DiG-SST frontier point with the smallest lag NOT BELOW this system's lag:
    # DiG-SST is given at least as much lag, so a win here is a win at matched-or-better lag for DiG-SST
    cand = [d for d in DIG if S[d]["AL"] >= q["AL"] - 1e-9]
    q["dig_ref"] = cand[0] if cand else None
    q["p_not_better_than_dig"] = None if (not q["dig_ref"] or k.startswith("DiG")) else float((np.sum(bs[k] <= bs[q["dig_ref"]]) + 1) / (len(bs[k]) + 1))
    q["p_not_better_than_lares"] = None if k == "LARES" else float((np.sum(bs[k] <= bs["LARES"]) + 1) / (len(bs[k]) + 1))
json.dump({"n": len(common), "systems": S, "selected_on_valid": SEL}, open("results/lares_d_values.json", "w", encoding="utf8"), indent=1)
f = lambda v, d=1: "-" if v is None else f"{v:.{d}f}"
pf = lambda p: "-" if p is None else ("%.4f" % p)
L = ["# LARES-D on the IWSLT'14 De-En TEST set\n",
     f"{len(common)} sentences, lower-cased. Settings were chosen on the validation set (results/tune_valid.md) and run once here.",
     "DiG-SST frontier: best DiG-SST BLEU at each lag over all evaluated k and lambda. vs DiG: BLEU minus that frontier interpolated at the "
     "same AL ('-' outside its measured lag range: no extrapolation). p(DiG): paired bootstrap probability that the system is NOT better "
     "than the DiG-SST frontier point with the smallest lag not below its own (small = significantly better).\n",
     "| System | BLEU [95% CI] | METEOR | COMET | TER | AL | AP | AL_CA ms | ms/sent | vs DiG | DiG point | p(DiG) | p(LARES) |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for k in KEYS:
    q = S[k]
    L.append(f"| {k} | {q['BLEU']:.2f} [{q['ci'][0]:.1f}, {q['ci'][1]:.1f}] | {f(q.get('METEOR'))} | {f(q['COMET'], 3)} | {f(q.get('TER'))} | "
             f"{q['AL']:.2f} | {f(q['AP'], 2)} | {f(q['alca'], 0)} | {f(q['lat'], 0)} | {'-' if k.startswith('DiG') or q['vs_dig'] is None else '%+.2f' % q['vs_dig']} | "
             f"{'-' if k.startswith('DiG') else q['dig_ref']} | {pf(q['p_not_better_than_dig'])} | {pf(q['p_not_better_than_lares'])} |")
wins = [k for k in NEW if S[k]["vs_dig"] and S[k]["vs_dig"] > 0 and S[k]["p_not_better_than_dig"] is not None and S[k]["p_not_better_than_dig"] < 0.05
        and S[k]["dig_at_al"] is not None]
L += ["", "**Significantly better than DiG-SST at matched lag on the test set:** " + (", ".join(wins) if wins else "none")]
open("LARES_D_RESULTS.md", "w", encoding="utf8").write("\n".join(L) + "\n"); print("\n".join(L))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 600, "savefig.bbox": "tight"})
W = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]
fig, ax = plt.subplots(figsize=(4.8, 3.0))
def pts(ks, fmt, c, lab):
    ks = [k for k in ks if k in S]
    if ks:
        ks = sorted(ks, key=lambda k: S[k]["AL"]); y = np.array([S[k]["BLEU"] for k in ks]); ci = np.array([S[k]["ci"] for k in ks])
        ax.errorbar([S[k]["AL"] for k in ks], y, yerr=np.clip([y - ci[:, 0], ci[:, 1] - y], 0, None), fmt=fmt, color=c, capsize=2, ms=4.5, lw=1.1, label=lab)
pts(DIG, "v--", W[5], "DiG-SST ($k$ = 3–17)")
pts(["WaitK3"], "^", W[0], "Wait-3"); pts(["STACL"], "D", W[0], "STACL")
pts(["LARES"], "o", W[3], "LARES"); pts(["LARES_conf"], "s", W[1], "LARES + gate")
pts([k for k in NEW if "_hybrid_" in k], "*-", "#000000", "LARES-D (agreement or divergence)")
pts([k for k in NEW if "_dig_" in k or "_agree_" in k], "x", "#777777", "LARES-D ablations")
pts([k for k in NEW if k.startswith("LARES_PF")], "P", W[4], "LARES-PF, original decoder")
ax.set_xlabel("Average Lagging (source tokens)"); ax.set_ylabel("SacreBLEU")
ax.legend(frameon=False, fontsize=6, loc="lower right")
os.makedirs("figures", exist_ok=True); fig.savefig("figures/fig_lares_d.pdf"); fig.savefig("figures/fig_lares_d.png"); plt.close(fig)
with zipfile.ZipFile("lares_d_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for pat in ["LARES_D_RESULTS.md", "results/lares_d_values.json", "results/tune_valid.*", "results/selected.json", "results/comet.json",
                "results/sys/LD_*.json", "results/sys/LARES_PF_*.json", "results/sys/DiG_*.json", "results/timing_all/DiG_*.json", "results/timing_all/LD_*.json", "results/timing_all/LARES_PF_*.json",
                "figures/fig_lares_d.*", "runs/lares_d.log", "runs/pol_lares*.pt.log"]:
        for g in glob.glob(pat):
            z.write(g)
print("wrote LARES_D_RESULTS.md, figures/fig_lares_d.*, lares_d_results.zip")
