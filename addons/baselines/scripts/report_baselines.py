"""Baseline comparison table + quality-against-lag figure from results/sys/*.json."""
import json, glob, os, sys, zipfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lares.metrics import quality, bleu_stats, bootstrap

R = {os.path.basename(f)[:-5]: json.load(open(f, encoding="utf8")) for f in sorted(glob.glob("results/sys/*.json"))}
ROWS = [("WaitK3", "Wait-3 (STACL)"), ("WaitK5", "Wait-5"), ("WaitK9", "Wait-9"),
        ("MultiK1", "Multipath wait-k, k=1"), ("MultiK3", "Multipath wait-k, k=3"), ("MultiK5", "Multipath wait-k, k=5"),
        ("MultiK7", "Multipath wait-k, k=7"), ("MultiK9", "Multipath wait-k, k=9"),
        ("WaitK3_6x6", "Wait-3, 6+6-layer Transformer"),
        ("Retrans", "Offline model + re-translation"), ("Retrans_compact", "Compact offline model + re-translation"),
        ("LARES_tau2", "LARES, lag bound 2"), ("LARES", "LARES, lag bound 3 (paper setting)"), ("LARES_tau5", "LARES, lag bound 5"),
        ("LARES_tau7", "LARES, lag bound 7"), ("LARES_conf", "LARES + confidence gate"), ("LARES_offline", "LARES (offline)")]
ROWS = [(k, l) for k, l in ROWS if k in R]
if not ROWS:
    sys.exit("no results in results/sys")
common = set.intersection(*[set(R[k]["main"]) for k, _ in ROWS])          # sentences every system was scored on
mean = lambda x: float(np.mean([v for v in x if v is not None])) if any(v is not None for v in x) else float("nan")
S, stats, estats = {}, {}, {}
for k, _ in ROWS:
    r = R[k]; pos = {i: j for j, i in enumerate(r["ids"])}
    j = [pos[i] for i in sorted(common)]; je = [pos[i] for i in r["emergency"]]
    h, ref = [r["hyp"][i] for i in j], [r["ref"][i] for i in j]
    q = quality(h, ref); stats[k] = bleu_stats(h, ref)
    q["AL"], q["AP"] = mean([r["AL"][i] for i in j]), mean([r["AP"][i] for i in j])
    q["FR"] = 100 * sum(r["flicker"][i][0] for i in j) / max(1, sum(r["flicker"][i][1] for i in j)) if r.get("flicker") else 0.0
    q["lat"] = float(np.mean(r["latency_ms"])) if "latency_ms" in r else None
    q["alca"] = float(np.mean(r["AL_CA_ms"])) if r.get("AL_CA_ms") else None
    q["params"] = r["params_M"]
    q["eBLEU"] = quality([r["hyp"][i] for i in je], [r["ref"][i] for i in je])["BLEU"] if je else None
    S[k] = q
bs = bootstrap(stats)
for k in S:
    S[k]["ci"] = [float(x) for x in np.percentile(bs[k], [2.5, 97.5])]
    S[k]["p"] = float((np.sum(bs["LARES"] <= bs[k]) + 1) / (len(bs[k]) + 1)) if ("LARES" in bs and k != "LARES") else None
f = lambda v, d=1: "-" if v is None or v != v else f"{v:.{d}f}"
L = ["# Baseline comparison\n", f"IWSLT'14 De-En test, {len(common)} sentences, lower-cased SacreBLEU. p: paired bootstrap (10,000 resamples), "
     "probability that LARES (lag bound 3) is not better.\n",
     "| System | Params M | BLEU [95% CI] | METEOR | TER | AL | AP | AL_CA ms | ms/sent | Flicker % | Emergency-subset BLEU | p vs LARES |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for k, lab in ROWS:
    q = S[k]
    L.append(f"| {lab} | {q['params']:.1f} | {q['BLEU']:.1f} [{q['ci'][0]:.1f}, {q['ci'][1]:.1f}] | {f(q['METEOR'])} | {q['TER']:.1f} | {f(q['AL'], 2)} | "
             f"{f(q['AP'], 2)} | {f(q['alca'], 0)} | {f(q['lat'], 0)} | {q['FR']:.1f} | {f(q['eBLEU'])} | {'-' if q['p'] is None else '%.4f' % q['p']} |")
txt = "\n".join(L) + "\n"
open("results/baselines.md", "w", encoding="utf8").write(txt); open("BASELINES_RESULTS.md", "w", encoding="utf8").write(txt)
json.dump(S, open("results/baselines_summary.json", "w", encoding="utf8"), indent=1)
print(txt)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 600, "savefig.bbox": "tight"})
W = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]      # Wong (2011)
FAM = [("LARES (lag bound 2-7)", ["LARES_tau2", "LARES", "LARES_tau5", "LARES_tau7"], "o-"),
       ("Multipath wait-k (k = 1-9)", ["MultiK1", "MultiK3", "MultiK5", "MultiK7", "MultiK9"], "s--"),
       ("Wait-k, one model per k", ["WaitK3", "WaitK5", "WaitK9"], "^:"),
       ("Wait-3, 6+6 layers", ["WaitK3_6x6"], "D"), ("Offline + re-translation", ["Retrans"], "v"),
       ("Compact + re-translation", ["Retrans_compact"], "P")]
os.makedirs("figures", exist_ok=True)
fig, ax = plt.subplots(figsize=(5.6, 3.8))
for i, (lab, ks, st) in enumerate(FAM):
    ks = [k for k in ks if k in S]
    if ks:
        x = [S[k]["AL"] for k in ks]; y = np.array([S[k]["BLEU"] for k in ks]); ci = np.array([S[k]["ci"] for k in ks])
        ax.errorbar(x, y, yerr=np.clip([y - ci[:, 0], ci[:, 1] - y], 0, None), fmt=st, color=W[i], capsize=3, markersize=5, label=lab)
ax.set_xlabel("Average lagging (source tokens)"); ax.set_ylabel("SacreBLEU"); ax.set_ylim(0); ax.set_xlim(0)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.savefig("figures/fig_quality_latency.png"); fig.savefig("figures/fig_quality_latency.pdf")
with zipfile.ZipFile("lares_baselines_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for pat in ["BASELINES_RESULTS.md", "results/baselines*", "results/sys/*.json", "figures/fig_quality_latency.*", "runs/*.log"]:
        for g in glob.glob(pat):
            z.write(g)
print("figure and lares_baselines_results.zip written")
