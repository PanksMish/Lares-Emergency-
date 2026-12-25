"""Re-implemented external baselines of the accepted LARES manuscript: STACL, EdgeFormer, MobileNMT, DiG-SST (text).

    python scripts/run_ext.py              # train + evaluate all, then time every system on this machine, report
    python scripts/run_ext.py --dry        # print the commands only
    python scripts/run_ext.py --comet      # additionally score COMET (needs: pip install unbabel-comet; see instructions)

Resumable: every finished stage writes a marker in runs/; run the same command again after an interruption.
Nothing in the existing scripts/ or lares/ files is changed.
"""
import argparse, glob, os, subprocess, sys
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true"); ap.add_argument("--comet", action="store_true")
ap.add_argument("--epochs", default="50"); ap.add_argument("--lr", default="5e-4"); ap.add_argument("--warmup", default="4000")
ap.add_argument("--dropout", default="0.3"); ap.add_argument("--keep", default="5"); ap.add_argument("--eval-n", default="0")
ap.add_argument("--policy-steps", default="4000"); ap.add_argument("--eval-extra", default="")
ap.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)
a = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
PY = sys.executable
ENV = dict(os.environ, PYTHONUTF8="1", NLTK_ALLOW_PROXIED_URLOPEN="1")
for d in ("runs", "results/sys", "results/timing"):
    os.makedirs(d, exist_ok=True)


def sh(cmd, log=None):
    print(">>", " ".join(cmd), flush=True)
    if a.dry:
        return
    if log:
        with open(log, "a", encoding="utf8") as f:
            p = subprocess.Popen(cmd, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace")
            for line in p.stdout:
                sys.stdout.write(line); sys.stdout.flush(); f.write(line)
            if p.wait():
                sys.exit(f"FAILED: {' '.join(cmd)}  (see {log})")
    elif subprocess.run(cmd, env=ENV).returncode:
        sys.exit(f"FAILED: {' '.join(cmd)}")


done = lambda n: os.path.exists(f"runs/{n}.done")


def mark(n):
    if not a.dry:
        open(f"runs/{n}.done", "w").close()


def train(name, preset, *extra):
    if not done(name):
        sh([PY, "scripts/train_ext.py", "--save", f"runs/{name}.pt", "--preset", "cpu" if (a.smoke and preset in ("paper", "stacl")) else preset,
            "--lr", a.lr, "--warmup", a.warmup, "--dropout", a.dropout, "--max-tokens", "4096", "--max-len", "100",
            "--epochs", a.epochs, "--keep-epochs", a.keep, *extra], f"runs/{name}.log"); mark(name)
    if not os.path.exists(f"runs/{name}_avg.pt") or a.dry:
        sh([PY, "scripts/average.py", f"runs/{name}_avg.pt", *sorted(glob.glob(f"runs/{name}.pt.ep*")), f"runs/{name}.pt"])


def ev(name, ckpt, mode, *extra, timing=False):
    tag = ("time_" if timing else "eval_") + name
    if done(tag) or not (a.dry or os.path.exists(f"runs/{ckpt}.pt")):
        return
    if timing:
        args = ["--n", "100", "--emer-n", "1", "--timing-n", "100", "--out", "results/timing"]
    else:
        args = ["--n", a.eval_n, "--timing-n", "0", "--out", "results/sys", *a.eval_extra.split()]
    sh([PY, "scripts/eval_ext.py", "--name", name, "--ckpt", f"runs/{ckpt}.pt", "--mode", mode, *extra, *args],
       "runs/eval_ext.log"); mark(tag)


for f in ("scripts/train.py", "scripts/evaluate.py", "scripts/average.py", "data/iwslt14.tokenized.de-en/train.de"):
    if not os.path.exists(f):
        sys.exit(f"{f} not found - copy the add-on's files into the lares-repro folder")
sh([PY, "-m", "pip", "install", "-q", "sacrebleu", "sacremoses", "nltk", "subword-nmt", "matplotlib", "numpy"])
sh([PY, "-c", "import nltk; nltk.download('wordnet', quiet=True)"])
sh([PY, "-c", "import torch; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"])

# ------------------------------------------------------------------ training (same recipe as all other systems)
train("stacl", "stacl", "--waitk", "3")                          # STACL: wait-3, Transformer-base size
train("edgeformer", "edgeformer")                                # EdgeFormer, offline model
train("mobilenmt", "mobilenmt")                                  # MobileNMT-10MB, offline model
train("dig", "paper", "--prefix-full", "--alpha", "0.5")         # DiG-SST text variant: full + prefix-to-full pairs
if not done("dig_policy"):
    sh([PY, "scripts/train_dig_policy.py", "runs/dig_avg.pt", "runs/dig_policy.pt", "--steps", "40" if a.smoke else a.policy_steps],
       "runs/dig_policy.log"); mark("dig_policy")

# ------------------------------------------------------------------ quality on the test set (GPU; INT8 runs on CPU)
X = ["--extra", "data/emergency_phrases.tsv"]
DIG = ["--dig-policy", "runs/dig_policy.pt", "--dig-lambda", "0.1"]
ev("STACL", "stacl_avg", "waitk", "--k", "3", *X)
ev("EdgeFormer_RT", "edgeformer_avg", "retrans", *X)
ev("EdgeFormer_offline", "edgeformer_avg", "offline")
ev("MobileNMT_RT", "mobilenmt_avg", "retrans", "--int8", *X)
ev("MobileNMT_offline", "mobilenmt_avg", "offline", "--int8")
for k in ("3", "5", "9"):
    ev(f"DiG_k{k}", "dig_avg", "waitk", "--k", k, *DIG, *(X if k == "5" else []))

# ------------------------------------------------------------------ latency: every system timed on THIS machine
T = [("LARES", "lares_da", "stream", []), ("LARES_conf", "lares_da", "stream", ["--conf", "0.3", "--tau-max", "8", "--lookahead", "6"]),
     ("LARES_offline", "lares_da", "offline", []), ("WaitK3", "waitk3_avg", "waitk", ["--k", "3"]),
     ("WaitK5", "waitk5_avg", "waitk", ["--k", "5"]), ("WaitK9", "waitk9_avg", "waitk", ["--k", "9"]),
     ("WaitK3_6x6", "waitk3_6x6_avg", "waitk", ["--k", "3"]), ("Retrans", "full_avg", "retrans", []),
     ("Retrans_compact", "compact_avg", "retrans", []),
     ("STACL", "stacl_avg", "waitk", ["--k", "3"]), ("EdgeFormer_RT", "edgeformer_avg", "retrans", []),
     ("MobileNMT_RT", "mobilenmt_avg", "retrans", ["--int8"]), ("DiG_k5", "dig_avg", "waitk", ["--k", "5", *DIG])]
for name, ckpt, mode, extra in T:
    ev(name, ckpt, mode, *extra, timing=True)               # skipped automatically if that checkpoint is not here

if a.comet:
    sh([PY, "scripts/comet_score.py"], "runs/comet.log")
sh([PY, "scripts/report_ext.py"], "results/report_ext.log")
print("\nDONE. Send back lares_ext_results.zip (see also EXT_RESULTS.md).")
