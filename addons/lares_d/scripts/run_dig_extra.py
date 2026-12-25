"""Completes the DiG-SST curve on the TEST set at the lags where LARES-D was evaluated, then redoes the report.
DiG-SST reaches AL > 2.6 only with lambda = 0.05 (validation grid), so those settings are run here.
    python scripts/run_dig_extra.py          (~8 min)"""
import os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
PY = sys.executable; ENV = dict(os.environ, PYTHONUTF8="1")
JOBS = [(f"DiG_l005_k{k}", k, "0.05") for k in (9, 13, 17, 21, 25)]
for name, k, lam in JOBS:
    if os.path.exists(f"results/sys/{name}.json"):
        continue
    cmd = [PY, "scripts/eval_ext.py", "--name", name, "--ckpt", "runs/dig_avg.pt", "--mode", "waitk", "--k", str(k),
           "--dig-policy", "runs/dig_policy.pt", "--dig-lambda", lam, "--n", "0", "--timing-n", "0", "--out", "results/sys"]
    print(">>", " ".join(cmd), flush=True)
    if subprocess.call(cmd, env=ENV) != 0:
        sys.exit("FAILED: " + " ".join(cmd))
subprocess.call([PY, "scripts/comet_score.py"], env=ENV)
sys.exit(subprocess.call([PY, "scripts/report_lares_d.py"], env=ENV))
