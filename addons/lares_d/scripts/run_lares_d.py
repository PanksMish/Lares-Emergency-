"""LARES-D: everything in one resumable command (add-on; changes no existing file).

    python scripts/run_lares_d.py            # full run (~2.5 h on an RTX 3060)
    python scripts/run_lares_d.py --quick    # small validation grid (~1 h)
    python scripts/run_lares_d.py --dry      # print the commands only

1. prefix-to-full fine-tuning of LARES                       runs/lares_pf.pt
2. divergence predictors for LARES and LARES-PF               runs/pol_lares.pt, runs/pol_lares_pf.pt
3. policy tuning on the VALIDATION set (DiG-SST in the grid)  results/tune_valid.md, results/selected.json
4. the selected settings, once, on the TEST set               results/sys/LD_*.json
   + ablation: LARES-PF with the original LARES decoder       results/sys/LARES_PF_stream.json, LARES_PF_conf.json
   + DiG-SST at k = 21, 25 (so its curve covers LARES's lag)  results/sys/DiG_k21.json, DiG_k25.json
5. timing on this machine (same protocol as run_pending.py)   results/timing_all/LD_*.json
6. COMET                                                      results/comet.json
7. report                                                     LARES_D_RESULTS.md, figures/fig_lares_d.*, lares_d_results.zip
Run it on the SAME PC as run_pending.py, so that the timings stay comparable."""
import argparse, json, os, subprocess, sys
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true"); ap.add_argument("--quick", action="store_true")
ap.add_argument("--valid-n", default="3000"); ap.add_argument("--ft-epochs", default="8")
a = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
PY = sys.executable
ENV = dict(os.environ, PYTHONUTF8="1", NLTK_ALLOW_PROXIED_URLOPEN="1")
for d in ("runs", "results/sys", "results/timing_all", "figures"):
    os.makedirs(d, exist_ok=True)


def sh(cmd, must=True):
    print(">>", " ".join(cmd), flush=True)
    if a.dry:
        return True
    with open("runs/lares_d.log", "a", encoding="utf8") as f:
        p = subprocess.Popen(cmd, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace")
        for line in p.stdout:
            if "FutureWarning" in line or "torch.load(" in line:
                continue
            sys.stdout.write(line); sys.stdout.flush(); f.write(line)
        ok = p.wait() == 0
    if not ok and must:
        sys.exit(f"FAILED: {' '.join(cmd)}  (see runs/lares_d.log; run the same command again to resume)")
    return ok


done = lambda n: os.path.exists(f"runs/ld_{n}.done")
mark = lambda n: None if a.dry else open(f"runs/ld_{n}.done", "w").close()
for f in ("scripts/evaluate.py", "scripts/eval_ext.py", "scripts/train_dig_policy.py", "lares/ext_models.py",
          "lares/lares_d.py", "runs/lares_da.pt", "runs/dig_avg.pt", "runs/dig_policy.pt", "data/iwslt14.tokenized.de-en/test.de"):
    if not os.path.exists(f) and not a.dry:
        sys.exit(f"{f} not found. Run this in the lares-repro folder that ran run_pending.py (see LARES_D_INSTRUCTIONS.md).")

# 1 + 2
if not done("ft"):
    sh([PY, "scripts/ft_prefix_full.py", "runs/lares_da.pt", "runs/lares_pf.pt", "--epochs", a.ft_epochs]); mark("ft")
for ck, pol in (("runs/lares_da.pt", "runs/pol_lares.pt"), ("runs/lares_pf.pt", "runs/pol_lares_pf.pt")):
    tag = "pol_" + os.path.basename(pol)
    if not done(tag):
        sh([PY, "scripts/train_dig_policy.py", ck, pol, "--steps", "4000"]); mark(tag)

# 3
if not done("tune"):
    sh([PY, "scripts/tune_valid.py", "--n", a.valid_n] + (["--quick"] if a.quick else [])); mark("tune")

# 4 + 5
MODELS = {"LARES": ("runs/lares_da.pt", "runs/pol_lares.pt"), "LARES_PF": ("runs/lares_pf.pt", "runs/pol_lares_pf.pt")}
sel = json.load(open("results/selected.json")) if os.path.exists("results/selected.json") else {}
jobs = []
for tag, r in sel.items():
    ck, pol = MODELS[r["model"]]
    args = ["--ckpt", ck, "--mode", "waitk", "--k", str(r["k"]), "--pmode", r["mode"], "--agree-n", str(r["n"])]
    if r["mode"] != "agree":
        args += ["--policy", pol, "--lam", str(r["lam"])]
    jobs.append((tag, "scripts/eval_lares_d.py", args))
jobs += [(f"DiG_k{k}", "scripts/eval_ext.py", ["--ckpt", "runs/dig_avg.pt", "--mode", "waitk", "--k", str(k),
          "--dig-policy", "runs/dig_policy.pt", "--dig-lambda", "0.1"]) for k in (21, 25)]   # extends the DiG-SST curve
jobs += [("LARES_PF_stream", "scripts/eval_ext.py", ["--ckpt", "runs/lares_pf.pt", "--mode", "stream"]),
         ("LARES_PF_conf", "scripts/eval_ext.py", ["--ckpt", "runs/lares_pf.pt", "--mode", "stream", "--conf", "0.3", "--tau-max", "8", "--lookahead", "6"])]
for tag, script, args in jobs:
    if not done("test_" + tag):
        sh([PY, script, "--name", tag, *args, "--n", "0", "--timing-n", "0", "--out", "results/sys"]); mark("test_" + tag)
print("\nTIMING: close other programs; do not train on this PC until it finishes.\n")
for tag, script, args in jobs:
    if not done("time_" + tag):
        sh([PY, script, "--name", tag, *args, "--n", "100", "--emer-n", "1", "--timing-n", "100", "--out", "results/timing_all"]); mark("time_" + tag)

# 6 + 7
if not sh([PY, "scripts/comet_score.py"], must=False):
    print("COMET step failed or not installed: run scripts/comet_score.py in the COMET environment, then scripts/report_lares_d.py")
sh([PY, "scripts/report_lares_d.py"])
print("\nDONE. Send back lares_d_results.zip")
