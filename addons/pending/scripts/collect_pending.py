"""Collects every value still pending in the manuscript into results/pending_values.json and PENDING_RESULTS.md,
and redraws the two figures that depend on them (latency distribution, quality vs lag). Packs lares_pending_results.zip.
Quality: results/sys/*.json (full test set). Latency: results/timing_all/*.json (all systems timed on one machine).
COMET: results/comet.json."""
import glob, json, os, sys, zipfile
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, ROOT)
from lares import ext_models
ext_models.install()
from lares.metrics import quality, bleu_stats, bootstrap

load = lambda d: {os.path.basename(f)[:-5]: json.load(open(f, encoding="utf8")) for f in sorted(glob.glob(f"{d}/*.json"))}
R, TM = load("results/sys"), load("results/timing_all")
COMET = json.load(open("results/comet.json", encoding="utf8")) if os.path.exists("results/comet.json") else {}
KEYS = ["WaitK3", "WaitK5", "WaitK9", "WaitK3_6x6", "Retrans", "Retrans_compact", "STACL", "EdgeFormer_RT", "MobileNMT_RT",
        "DiG_k3", "DiG_k5", "DiG_k9", "DiG_k13", "DiG_k17", "LARES_tau2", "LARES", "LARES_tau5", "LARES_tau7", "LARES_conf", "LARES_offline"]
KEYS = [k for k in KEYS if k in R]
if "LARES" not in KEYS:
    sys.exit("results/sys/LARES.json is needed (copy it from the main run with --main-results)")
common = sorted(set.intersection(*[set(R[k]["main"]) for k in KEYS]))
mean = lambda x: float(np.mean([v for v in x if v is not None])) if any(v is not None for v in x) else None
S, stats = {}, {}
for k in KEYS:
    r = R[k]; pos = {i: j for j, i in enumerate(r["ids"])}; j = [pos[i] for i in common]
    h, ref = [r["hyp"][i] for i in j], [r["ref"][i] for i in j]
    q = {kk: float(v) for kk, v in quality(h, ref).items() if isinstance(v, (int, float))}
    stats[k] = bleu_stats(h, ref)
    q["AL"], q["AP"] = mean([r["AL"][i] for i in j]), mean([r["AP"][i] for i in j])
    q["FR"] = 100 * sum(r["flicker"][i][0] for i in j) / max(1, sum(r["flicker"][i][1] for i in j)) if r.get("flicker") else 0.0
    t = TM.get(k)
    q["lat"] = mean(t["latency_ms"]) if t and t.get("latency_ms") else None
    q["alca"] = mean(t["AL_CA_ms"]) if t and t.get("AL_CA_ms") else None
    q["COMET"] = COMET.get(k, {}).get("COMET")
    S[k] = q
bs = bootstrap(stats)
for k in S:
    S[k]["ci"] = [float(x) for x in np.percentile(bs[k], [2.5, 97.5])]
    S[k]["p"] = None if k == "LARES" else float((np.sum(bs["LARES"] <= bs[k]) + 1) / (len(bs[k]) + 1))
V = json.load(open("results/versions.json", encoding="utf8")) if os.path.exists("results/versions.json") else {}
json.dump({"n_sentences": len(common), "systems": S, "versions": V}, open("results/pending_values.json", "w", encoding="utf8"), indent=1)

f = lambda v, d=1: "-" if v is None else f"{v:.{d}f}"
L = ["# Pending values for the LARES manuscript\n", f"IWSLT'14 De-En test, {len(common)} sentences, lower-cased. "
     "Latency / AL_CA: one sentence at a time, one CPU thread, all systems on the machine that ran run_pending.py.\n",
     "| System | BLEU [95% CI] | METEOR | COMET | TER | AL | AP | AL_CA ms | ms/sent | FR % | p vs LARES |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for k in KEYS:
    q = S[k]
    L.append(f"| {k} | {q['BLEU']:.1f} [{q['ci'][0]:.1f}, {q['ci'][1]:.1f}] | {f(q.get('METEOR'))} | {f(q['COMET'], 3)} | {q['TER']:.1f} | "
             f"{f(q['AL'], 2)} | {f(q['AP'], 2)} | {f(q['alca'], 0)} | {f(q['lat'], 0)} | {q['FR']:.1f} | {'-' if q['p'] is None else '%.4f' % q['p']} |")
L += ["", "Versions: " + json.dumps(V)]
txt = "\n".join(L) + "\n"; open("PENDING_RESULTS.md", "w", encoding="utf8").write(txt); print(txt)

# ------------------------------------------------------------------ figures (same style as the manuscript)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 600, "savefig.bbox": "tight"})
W = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]
save = lambda fig, n: (fig.savefig(f"figures/{n}.pdf"), fig.savefig(f"figures/{n}.png"), plt.close(fig))

# latency distribution
B = [("WaitK3", "Wait-3", W[0]), ("WaitK5", "Wait-5", W[0]), ("WaitK9", "Wait-9", W[0]), ("WaitK3_6x6", "Wait-3\n6+6", W[0]),
     ("STACL", "STACL", W[0]), ("DiG_k5", "DiG k5", W[5]), ("LARES", "LARES", W[3]), ("LARES_conf", "LARES\n+gate", W[1]),
     ("LARES_offline", "LARES\noffline", W[2]), ("Retrans_compact", "Compact\n+RT", W[4]), ("MobileNMT_RT", "MobileNMT\n+RT", W[4]),
     ("EdgeFormer_RT", "EdgeFormer\n+RT", W[4]), ("Retrans", "Offline\n+RT", W[4])]
B = [b for b in B if b[0] in TM and TM[b[0]].get("latency_ms")]
if B:
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    bp = ax.boxplot([TM[k]["latency_ms"] for k, *_ in B], patch_artist=True, widths=0.6, showfliers=False, medianprops=dict(color="k", lw=0.9))
    for pa, (_, _, c) in zip(bp["boxes"], B):
        pa.set_facecolor(c); pa.set_alpha(0.8)
    ax.set_yscale("log"); ax.set_ylabel("Compute latency per sentence (ms)")
    ax.set_xticks(range(1, len(B) + 1)); ax.set_xticklabels([l for _, l, _ in B], fontsize=6, rotation=45, ha="right", rotation_mode="anchor")
    save(fig, "fig3b_latency_distribution")

# quality vs lag
fig, ax = plt.subplots(figsize=(4.8, 3.0))
def line(ks, fmt, c, label):
    ks = [k for k in ks if k in S]
    if not ks:
        return
    y = np.array([S[k]["BLEU"] for k in ks]); ci = np.array([S[k]["ci"] for k in ks])
    ax.errorbar([S[k]["AL"] for k in ks], y, yerr=np.clip([y - ci[:, 0], ci[:, 1] - y], 0, None), fmt=fmt, color=c, capsize=2.5, markersize=4.5, lw=1.1, label=label)
line(["LARES_tau2", "LARES", "LARES_tau5", "LARES_tau7"], "o-", W[3], r"LARES ($\tau$ = 2, 3, 5, 7)")
line(["LARES_conf"], "s", W[1], "LARES + confidence gate")
line(["WaitK3", "WaitK5", "WaitK9"], "^:", W[0], "Wait-$k$ ($k$ = 3, 5, 9)")
line(["WaitK3_6x6"], "d", W[0], "Wait-3, 6+6 layers")
line(["STACL"], "D", W[0], "STACL")
line(["DiG_k3", "DiG_k5", "DiG_k9", "DiG_k13", "DiG_k17"], "v--", W[5], "DiG-SST text ($k$ = 3, 5, 9, 13, 17)")
line(["Retrans"], "h", "#000000", "Offline 3+3 + RT")
line(["Retrans_compact"], "P", W[4], "Compact + RT")
line(["EdgeFormer_RT"], "X", W[4], "EdgeFormer + RT")
line(["MobileNMT_RT"], "p", W[4], "MobileNMT + RT")
if "LARES_offline" in S:
    ax.axhline(S["LARES_offline"]["BLEU"], color=W[2], lw=1, ls="--", label="LARES offline")
ax.set_xlabel("Average Lagging (source tokens)"); ax.set_ylabel("SacreBLEU"); ax.set_xlim(0, 11); ax.set_ylim(0, 36)
ax.legend(frameon=False, fontsize=5.8, loc="lower right", ncol=2, columnspacing=0.8, handletextpad=0.4)
save(fig, "figR_quality_lag")

with zipfile.ZipFile("lares_pending_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for pat in ["PENDING_RESULTS.md", "results/pending_values.json", "results/versions.json", "results/comet.json",
                "results/sys/DiG_k13.json", "results/sys/DiG_k17.json", "results/timing_all/*.json", "figures/fig3b_latency_distribution.*",
                "figures/figR_quality_lag.*", "runs/pending.log"]:
        for g in glob.glob(pat):
            z.write(g)
print("wrote PENDING_RESULTS.md, results/pending_values.json, figures/, lares_pending_results.zip")
