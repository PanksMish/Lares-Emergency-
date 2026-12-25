"""Extra baselines for the LARES comparison. Adds new files only; nothing from the main run is changed.

    python scripts/run_baselines.py            # train + evaluate all extra baselines, write the report
    python scripts/run_baselines.py --dry      # only print the commands

Baselines:  wait-5 and wait-9 (one model each) | multipath wait-k, decoded at k = 1,3,5,7,9 |
            wait-3 with a 6+6-layer Transformer | offline model + re-translation | compact offline model +
            re-translation.   If runs/lares_da.pt exists, LARES is also decoded at lag bounds 2, 5 and 7.
Run it after (not during) the main run. Re-running resumes; finished stages are skipped.
"""
import argparse, glob, os, subprocess, sys
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true"); ap.add_argument("--epochs", default="50")
ap.add_argument("--lr", default="5e-4"); ap.add_argument("--warmup", default="4000"); ap.add_argument("--dropout", default="0.3")
ap.add_argument("--keep", default="5"); ap.add_argument("--eval-n", default="0")
ap.add_argument("--eval-extra", default=""); ap.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)
a = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
PY = sys.executable
ENV = dict(os.environ, PYTHONUTF8="1", NLTK_ALLOW_PROXIED_URLOPEN="1")
os.makedirs("runs", exist_ok=True); os.makedirs("results/sys", exist_ok=True)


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


def train(name, *extra, preset="paper"):
    if not done(name):
        sh([PY, "scripts/train_baselines.py", "--save", f"runs/{name}.pt", "--preset", "cpu" if (a.smoke and preset != "compact") else preset,
            "--lr", a.lr, "--warmup", a.warmup, "--dropout", a.dropout, "--max-tokens", "4096", "--max-len", "100",
            "--epochs", a.epochs, "--keep-epochs", a.keep, *extra], f"runs/{name}.log"); mark(name)
    if not os.path.exists(f"runs/{name}_avg.pt") or a.dry:
        sh([PY, "scripts/average.py", f"runs/{name}_avg.pt", *sorted(glob.glob(f"runs/{name}.pt.ep*")), f"runs/{name}.pt"])


def with_k(src, k):
    """Copy of a wait-k checkpoint whose decoding lag is set to k."""
    dst = f"runs/{src}_k{k}.pt"
    sh([PY, "-c", f"import torch; c=torch.load('runs/{src}.pt', map_location='cpu'); c['cfg']['waitk']={k}; torch.save(c, '{dst}')"])
    return f"{src}_k{k}"


def ev(name, ckpt, mode, *extra):
    if not done("eval_" + name):
        sh([PY, "scripts/evaluate.py", "--n", a.eval_n, "--name", name, "--ckpt", f"runs/{ckpt}.pt", "--mode", mode,
            *extra, *a.eval_extra.split()], "runs/eval_baselines.log"); mark("eval_" + name)


for f in ("scripts/train.py", "scripts/evaluate.py", "scripts/average.py", "data/iwslt14.tokenized.de-en/train.de"):
    if not os.path.exists(f):
        sys.exit(f"{f} not found - copy the add-on's scripts/ files into the lares-repro/scripts folder")
X, NT = ["--extra", "data/emergency_phrases.tsv"], ["--timing-n", "0"]

train("waitk5", "--waitk", "5"); ev("WaitK5", "waitk5_avg", "waitk", "--k", "5", *X)
train("waitk9", "--waitk", "9"); ev("WaitK9", "waitk9_avg", "waitk", "--k", "9", *X)
train("multik", "--waitk-multi")
ev("MultiK3", "multik_avg", "waitk", "--k", "3", *X)
for k in (1, 5, 7, 9):
    if not done(f"eval_MultiK{k}"):
        ev(f"MultiK{k}", with_k("multik_avg", k), "waitk", "--k", str(k), *NT)
train("waitk3_6x6", "--waitk", "3", preset="waitk6"); ev("WaitK3_6x6", "waitk3_6x6_avg", "waitk", "--k", "3", *X)
train("full"); ev("Retrans", "full_avg", "retrans", *X)
train("compact", preset="compact"); ev("Retrans_compact", "compact_avg", "retrans", *X)
if os.path.exists("runs/lares_da.pt") or a.dry:
    for t in ("2", "5", "7"):
        ev("LARES_tau" + t, "lares_da", "stream", "--tau", t, *NT)
else:
    print("runs/lares_da.pt not found - skipping the LARES lag-bound sweep (run the main pipeline first)")
sh([PY, "scripts/report_baselines.py"], "results/report_baselines.log")
print("\nDONE. Send back lares_baselines_results.zip (see also BASELINES_RESULTS.md).")
