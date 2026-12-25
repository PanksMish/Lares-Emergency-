r"""Writes the measured values from results/pending_values.json into main_elsevier.tex.

    python scripts/fill_paper.py results/pending_values.json path/to/main_elsevier.tex

Writes main_elsevier_filled.tex next to the input (the original is not changed) and prints every number in the running
text that must be re-checked by hand (latencies quoted in prose, the DiG-SST sentence, abstract and conclusion).
Table 3: every orange \est cell is replaced; latency and AL_CA are replaced in EVERY row, because all systems are now
timed on one machine. Copy figures/fig3b_latency_distribution.png and figures/figR_quality_lag.pdf next to the .tex.
"""
import json, re, sys
vals, tex = sys.argv[1], sys.argv[2]
P = json.load(open(vals, encoding="utf8")); S, V = P["systems"], P.get("versions", {})
t = open(tex, encoding="utf8").read()
ROW = {"Wait-3": "WaitK3", "Wait-5": "WaitK5", "Wait-9": "WaitK9", "Wait-3 (6+6)": "WaitK3_6x6",
       "Offline + re-translation": "Retrans", "Compact + re-translation": "Retrans_compact", "STACL (re-impl.)": "STACL",
       "EdgeFormer (re-impl.) + wrapper": "EdgeFormer_RT", "MobileNMT (re-impl., INT8) + wrapper": "MobileNMT_RT",
       r"DiG-SST (text), $k$=3": "DiG_k3", r"DiG-SST (text), $k$=5": "DiG_k5", r"DiG-SST (text), $k$=9": "DiG_k9",
       r"DiG-SST (text), $k$=13": "DiG_k13", r"DiG-SST (text), $k$=17": "DiG_k17", r"LARES, $\tau$=2": "LARES_tau2",
       r"\textbf{LARES, $\tau$=3 (default)}": "LARES", r"LARES, $\tau$=5": "LARES_tau5", r"LARES, $\tau$=7": "LARES_tau7",
       "LARES + gate": "LARES_conf", "LARES (offline)": "LARES_offline"}
f = lambda v, d: "--" if v is None else f"{v:.{d}f}"
pv = lambda p: "--" if p is None else ("1.00" if p > 0.995 else f"{p:.4f}" if p < 0.01 else f"{p:.2f}")
s0 = t.index("Model & BLEU [95"); s1 = t.index(r"\end{tabular}", s0)
lines = t[s0:s1].split("\n"); out = []; todo = []
for ln in lines:
    c = ln.split(" & ")
    if len(c) != 11:
        out.append(ln); continue
    lab = re.sub(r"^\\(chg|est)\{(.*)\}$", r"\2", c[0].strip())
    k = ROW.get(lab)
    if k is None or k not in S:
        out.append(ln)
        if k is not None:
            todo.append(f"Table 3 row '{lab}': no result for {k}")
        continue
    q = S[k]; new = list(c)
    est = lambda cell: "\\est{" in cell or "\\xm{" in cell or "\\tbd{" in cell
    W = lambda x: "\\chg{%s}" % x
    if est(c[0]):
        new[0] = W(lab)
    if est(c[1]):
        b = f"{q['BLEU']:.1f} [{q['ci'][0]:.1f}, {q['ci'][1]:.1f}]"
        new[1] = W("\\textbf{%.1f} [%.1f, %.1f]" % (q["BLEU"], *q["ci"]) if k == "LARES" else b)
    for i, key, d in [(2, "METEOR", 1), (3, "COMET", 3), (4, "TER", 1), (5, "AL", 2), (6, "AP", 2), (9, "FR", 1)]:
        if est(c[i]):
            new[i] = W(f(q.get(key), d))
    if q.get("lat") is not None:                       # one machine for all rows
        new[7], new[8] = W(f(q["alca"], 0)), W(f(q["lat"], 0))
    tail = c[10]; end = tail[tail.rfind("}") + 1:] if est(tail) else ""
    if est(tail):
        new[10] = W(pv(q["p"])) + end
    out.append(" & ".join(new))
t = t[:s0] + "\n".join(out) + t[s1:]
# caption (only once no estimate is left in the table)
if "\\est{" not in t[t.index("Model & BLEU [95"):t.index(r"\end{tabular}", t.index("Model & BLEU [95"))]:
  t = re.sub(r"\\est\{Values in orange are provisional estimates.*?\}\s*\$\^\{\\dagger\}\$Timed on a second machine; not directly comparable with the LARES and wait-\$k\$ timings\.",
           "All systems were timed on the same machine.", t, flags=re.S)
# versions / hardware
if V:
    t = t.replace(r"\est{PyTorch 2.7, CUDA 12.8}", f"PyTorch {V.get('torch', '?')}, CUDA {V.get('cuda', '?')}")
    if V.get("gpu"):
        t = re.sub(r"\\est\{GeForce RTX[^}]*\}", V["gpu"].replace("NVIDIA ", ""), t)
    if V.get("cpu"):
        t = re.sub(r"\\est\{Intel Core Ultra 7 265K\}", V["cpu"], t)
    if V.get("sacrebleu"):
        t = t.replace(r"\est{version 2.5.1}", f"version:{V['sacrebleu']}")
# figures
t = t.replace("{figR_quality_lag_est.pdf}", "{figR_quality_lag.pdf}")
t = t.replace(r" \est{Hollow orange markers (DiG-SST $k=13$, 17) are provisional estimates.}", "")
t = t.replace(r" \est{Panel (a) is a provisional illustration drawn around the measured mean latencies, not the per-sentence measurements.} $^{\dagger}$Timed on a second machine.", "")
# DiG sentence
if "DiG_k13" in S and "DiG_k17" in S:
    a, b = S["DiG_k13"], S["DiG_k17"]
    t = re.sub(r"\\est\{extrapolating to \$k=13\$ and 17.*?runs in progress\)\.\}",
               f"at $k=13$ and 17, DiG-SST reaches {a['BLEU']:.1f} and {b['BLEU']:.1f} BLEU at AL {a['AL']:.2f} and {b['AL']:.2f} "
               f"(paired bootstrap $p={pv(a['p'])}$ and ${pv(b['p'])}$ against default LARES).", t, flags=re.S)
    todo.append(f"DiG-SST k=13: {a['BLEU']:.1f} BLEU @ AL {a['AL']:.2f}; LARES default: {S['LARES']['BLEU']:.1f} @ {S['LARES']['AL']:.2f}. "
                "If DiG-SST is level or better at equal or lower lag, rewrite the RQ1 sentences in the abstract, Sec. 5.1 and the conclusion.")
out_path = tex[:-4] + "_filled.tex"; open(out_path, "w", encoding="utf8").write(t)
left = [m.group(0)[:70] for ln in t.split("\n") if not ln.lstrip().startswith("%") for m in re.finditer(r"\\est\{[^}]*", ln)]
print("wrote", out_path)
print(f"\n{len(left)} \\est markers left" + (":\n  " + "\n  ".join(left) if left else " - none."))
L = S["LARES"]
todo += [f"Prose latencies to update from PENDING_RESULTS.md (Sec. 2.4, 5.2, abstract, conclusion): LARES {f(L.get('lat'), 0)} ms, "
         f"gate {f(S.get('LARES_conf', {}).get('lat'), 0)} ms, offline {f(S.get('LARES_offline', {}).get('lat'), 0)} ms, "
         f"wait-k {', '.join(f(S[k].get('lat'), 0) for k in ('WaitK3', 'WaitK5', 'WaitK9') if k in S)} ms, AL_CA LARES {f(L.get('alca'), 0)} ms.",
         "Remove the \\xm macro uses if any remain; delete the dagger note under Fig. 3 if still present."]
print("\nCHECK BY HAND:\n- " + "\n- ".join(todo))
