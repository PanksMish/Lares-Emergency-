"""One comparison table for all systems (existing + re-implemented external baselines) and a quality-lag figure.
Quality: results/sys/*.json (full test set).  Latency: results/timing/*.json (all timed on the machine that ran
run_ext.py; systems without a timing file show '-').  COMET: results/comet.json if present."""
import glob, io, json, os, sys, zipfile
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, ROOT)
import torch
from lares import ext_models
ext_models.install()
import lares.model as M
from lares.metrics import quality, bleu_stats, bootstrap

load = lambda d: {os.path.basename(f)[:-5]: json.load(open(f, encoding="utf8")) for f in sorted(glob.glob(f"{d}/*.json"))}
R, TM = load("results/sys"), load("results/timing")
COMET = json.load(open("results/comet.json", encoding="utf8")) if os.path.exists("results/comet.json") else {}
# key, label, checkpoint (for size), INT8?, accepted-manuscript row it stands in for
ROWS = [("STACL", "STACL (wait-3, Transformer-base 6+6)", "stacl_avg", False, "STACL"),
        ("WaitK3_6x6", "Wait-3, 6+6 (Fairseq waitk_transformer config)", "waitk3_6x6_avg", False, "SimulEval"),
        ("WaitK3", "Wait-3, 3+3", "waitk3_avg", False, ""), ("WaitK5", "Wait-5, 3+3", "waitk5_avg", False, ""),
        ("WaitK9", "Wait-9, 3+3", "waitk9_avg", False, ""),
        ("EdgeFormer_RT", "EdgeFormer (re-impl.) + 0.5 s chunk wrapper", "edgeformer_avg", False, "EdgeFormer"),
        ("MobileNMT_RT", "MobileNMT-10MB (re-impl., INT8) + 0.5 s chunk wrapper", "mobilenmt_avg", True, "MobileNMT"),
        ("DiG_k3", "DiG-SST text variant, k=3, lambda=0.1", "dig_avg", False, ""),
        ("DiG_k5", "DiG-SST text variant, k=5, lambda=0.1", "dig_avg", False, "DiG-SST"),
        ("DiG_k9", "DiG-SST text variant, k=9, lambda=0.1", "dig_avg", False, ""),
        ("Retrans", "Offline 3+3 + re-translation", "full_avg", False, ""),
        ("Retrans_compact", "Compact 2+2 + re-translation", "compact_avg", False, ""),
        ("LARES", "LARES, lag bound 3", "lares_da", False, "LARES (streaming)"),
        ("LARES_conf", "LARES + confidence gate", "lares_da", False, ""),
        ("EdgeFormer_offline", "EdgeFormer (re-impl.), offline", "edgeformer_avg", False, ""),
        ("MobileNMT_offline", "MobileNMT-10MB (re-impl., INT8), offline", "mobilenmt_avg", True, ""),
        ("LARES_offline", "LARES, offline", "lares_da", False, "LARES (offline)")]
ACCEPTED = {"STACL": (25.2, 41.6, 61.5, 350, 4.2), "SimulEval": (23.5, 38.8, 64.2, 400, 3.8),
            "EdgeFormer": (29.8, 49.1, 57.8, 210, 2.9), "MobileNMT": (19.4, 32.0, 70.3, 104, 1.5),
            "DiG-SST": (31.8, 52.6, 54.1, 230, 2.7), "LARES (streaming)": (35.6, 58.4, 49.6, 170, 2.1),
            "LARES (offline)": (37.4, 60.1, 47.9, 120, 21.4)}
ROWS = [r for r in ROWS if r[0] in R]
if not ROWS:
    sys.exit("no results in results/sys")


def size_mb(ckpt, int8):
    p = f"runs/{ckpt}.pt"
    if not os.path.exists(p):
        return None, None
    ck = torch.load(p, map_location="cpu")
    m = M.LARES(**ck["cfg"]); m.load_state_dict(ck["model"]); m.eval()
    params = M.n_params(m) / 1e6
    if int8:
        m = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
        b = io.BytesIO(); torch.save(m.state_dict(), b)
        return params, b.tell() / 2 ** 20
    return params, params * 4 / 1.048576


common = set.intersection(*[set(R[k]["main"]) for k, *_ in ROWS])
mean = lambda x: float(np.mean([v for v in x if v is not None])) if any(v is not None for v in x) else float("nan")
S, stats = {}, {}
for k, lab, ck, i8, acc in ROWS:
    r = R[k]; pos = {i: j for j, i in enumerate(r["ids"])}
    j = [pos[i] for i in sorted(common)]; je = [pos[i] for i in r["emergency"]]
    h, ref = [r["hyp"][i] for i in j], [r["ref"][i] for i in j]
    q = quality(h, ref); stats[k] = bleu_stats(h, ref)
    q["AL"], q["AP"] = mean([r["AL"][i] for i in j]), mean([r["AP"][i] for i in j])
    q["FR"] = 100 * sum(r["flicker"][i][0] for i in j) / max(1, sum(r["flicker"][i][1] for i in j)) if r.get("flicker") else 0.0
    q["eBLEU"] = quality([r["hyp"][i] for i in je], [r["ref"][i] for i in je])["BLEU"] if je else None
    t = TM.get(k)
    q["lat"] = float(np.mean(t["latency_ms"])) if t and t.get("latency_ms") else None
    q["alca"] = float(np.mean(t["AL_CA_ms"])) if t and t.get("AL_CA_ms") else None
    q["COMET"] = COMET.get(k, {}).get("COMET")
    q["params"], q["MB"] = size_mb(ck, i8)
    if q["params"] is None:
        q["params"] = r["params_M"]; q["MB"] = r["size_fp32_MB"] if not i8 else None
    S[k] = q
bs = bootstrap(stats)
for k in S:
    S[k]["ci"] = [float(x) for x in np.percentile(bs[k], [2.5, 97.5])]
    S[k]["p"] = float((np.sum(bs["LARES"] <= bs[k]) + 1) / (len(bs[k]) + 1)) if ("LARES" in bs and k != "LARES") else None

f = lambda v, d=1: "-" if v is None or v != v else f"{v:.{d}f}"
L = ["# Comparison with the re-implemented baselines of the accepted manuscript\n",
     f"IWSLT'14 De-En test, {len(common)} sentences, lower-cased. p: paired bootstrap (10,000) probability that LARES "
     "(lag bound 3) is not better in BLEU. Latency and AL_CA: one sentence at a time, one CPU thread, all on the machine "
     "that ran run_ext.py ('-' = not timed there). Size: FP32, INT8 for MobileNMT.\n",
     "| System | Params M | Size MB | BLEU [95% CI] | METEOR | COMET | TER | AL | AP | AL_CA ms | ms/sent | Flicker % | Emerg. BLEU | p vs LARES |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for k, lab, *_ in ROWS:
    q = S[k]
    L.append(f"| {lab} | {f(q['params'])} | {f(q['MB'])} | {q['BLEU']:.1f} [{q['ci'][0]:.1f}, {q['ci'][1]:.1f}] | {f(q['METEOR'])} | "
             f"{f(q['COMET'], 3)} | {q['TER']:.1f} | {f(q['AL'], 2)} | {f(q['AP'], 2)} | {f(q['alca'], 0)} | {f(q['lat'], 0)} | "
             f"{q['FR']:.1f} | {f(q['eBLEU'])} | {'-' if q['p'] is None else '%.4f' % q['p']} |")
L += ["", "## Accepted manuscript vs this run\n", "| Accepted-manuscript row | BLEU acc. / now | METEOR acc. / now | TER acc. / now | ms acc. / now | AL acc. / now |",
      "|---|---|---|---|---|---|"]
for k, lab, ck, i8, acc in ROWS:
    if acc in ACCEPTED:
        a_, q = ACCEPTED[acc], S[k]
        L.append(f"| {acc} ({k}) | {a_[0]} / {q['BLEU']:.1f} | {a_[1]} / {f(q['METEOR'])} | {a_[2]} / {q['TER']:.1f} | {a_[3]} / {f(q['lat'], 0)} | {a_[4]} / {f(q['AL'], 2)} |")
txt = "\n".join(L) + "\n"
open("EXT_RESULTS.md", "w", encoding="utf8").write(txt)
json.dump(S, open("results/ext_summary.json", "w", encoding="utf8"), indent=1)
print(txt)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 600, "savefig.bbox": "tight"})
W = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000"]
FAM = [("LARES", ["LARES"], "o", W[3]), ("LARES + gate", ["LARES_conf"], "s", W[1]),
       ("Wait-$k$ 3+3 ($k$=3,5,9)", ["WaitK3", "WaitK5", "WaitK9"], "^:", W[0]),
       ("STACL (6+6 base)", ["STACL"], "D", W[5]), ("Wait-3 6+6 (Fairseq cfg.)", ["WaitK3_6x6"], "d", W[5]),
       ("DiG-SST text ($k$=3,5,9)", ["DiG_k3", "DiG_k5", "DiG_k9"], "v--", W[2]),
       ("EdgeFormer + wrapper", ["EdgeFormer_RT"], "P", W[4]), ("MobileNMT INT8 + wrapper", ["MobileNMT_RT"], "X", W[4]),
       ("Offline 3+3 + re-transl.", ["Retrans"], "h", W[6])]
fig, ax = plt.subplots(figsize=(5.4, 3.6))
for lab, ks, st, c in FAM:
    ks = [k for k in ks if k in S]
    if ks:
        x = [S[k]["AL"] for k in ks]; y = np.array([S[k]["BLEU"] for k in ks]); ci = np.array([S[k]["ci"] for k in ks])
        ax.errorbar(x, y, yerr=np.clip([y - ci[:, 0], ci[:, 1] - y], 0, None), fmt=st, color=c, capsize=2.5, markersize=4.5, lw=1.1, label=lab)
if "LARES_offline" in S:
    ax.axhline(S["LARES_offline"]["BLEU"], color=W[2], lw=1, ls="--", label="LARES offline")
ax.set_xlabel("Average Lagging (source tokens)"); ax.set_ylabel("SacreBLEU"); ax.set_ylim(0); ax.set_xlim(0)
ax.legend(frameon=False, fontsize=6.5, loc="lower right", ncol=2, columnspacing=0.8, handletextpad=0.4)
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/fig_ext_quality_latency.png"); fig.savefig("figures/fig_ext_quality_latency.pdf")
with zipfile.ZipFile("lares_ext_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for pat in ["EXT_RESULTS.md", "results/ext_summary.json", "results/comet.json", "results/sys/*.json", "results/timing/*.json",
                "figures/fig_ext_quality_latency.*", "runs/*.log"]:
        for g in glob.glob(pat):
            z.write(g)
print("figure and lares_ext_results.zip written")
