"""LARES -- the runs still pending for the Elsevier manuscript (add-on; changes no existing file).

    python scripts/run_pending.py --main-results PATH_TO_MAIN_RUN/results/sys     # everything
    python scripts/run_pending.py --dry                                            # print the commands only
    python scripts/run_pending.py --skip-timing                                    # quality + COMET only

Steps
  1. DiG-SST at k = 13 and 17 (quality on the full test set)                      -> results/sys/DiG_k13.json, DiG_k17.json
  2. copies the main run's per-system outputs (wait-5/9, 6+6, re-translation,
     LARES tau sweep) into results/sys, so COMET can score them                   -> results/sys/*.json
  3. COMET for every system that has no score yet                                  -> results/comet.json
  4. re-times EVERY system on this one machine (100 sentences, one CPU thread)    -> results/timing_all/*.json
  5. software / hardware versions                                                  -> results/versions.json
  6. collect_pending.py: table, values for the paper, figures                      -> PENDING_RESULTS.md, results/pending_values.json,
                                                                                      figures/fig3b_latency_distribution.*, figures/figR_quality_lag.*
Resumable: finished steps leave a marker runs/pend_*.done; run the same command again after an interruption.
"""
import argparse, glob, json, os, platform, shutil, subprocess, sys
ap = argparse.ArgumentParser()
ap.add_argument("--main-results", default="", help="results/sys folder of the main run (run_gpu.py + run_baselines.py)")
ap.add_argument("--dry", action="store_true"); ap.add_argument("--skip-timing", action="store_true")
ap.add_argument("--skip-comet", action="store_true"); ap.add_argument("--timing-n", default="100")
a = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
PY = sys.executable
ENV = dict(os.environ, PYTHONUTF8="1", NLTK_ALLOW_PROXIED_URLOPEN="1")
for d in ("runs", "results/sys", "results/timing_all", "figures"):
    os.makedirs(d, exist_ok=True)


def sh(cmd, log="runs/pending.log", must=True):
    print(">>", " ".join(cmd), flush=True)
    if a.dry:
        return True
    with open(log, "a", encoding="utf8") as f:
        p = subprocess.Popen(cmd, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace")
        for line in p.stdout:
            sys.stdout.write(line); sys.stdout.flush(); f.write(line)
        ok = p.wait() == 0
    if not ok and must:
        sys.exit(f"FAILED: {' '.join(cmd)}  (see {log})")
    return ok


done = lambda n: os.path.exists(f"runs/pend_{n}.done")
mark = lambda n: None if a.dry else open(f"runs/pend_{n}.done", "w").close()
have = lambda ck: os.path.exists(f"runs/{ck}.pt")

for f in ("scripts/evaluate.py", "scripts/eval_ext.py", "lares/ext_models.py", "data/iwslt14.tokenized.de-en/test.de"):
    if not os.path.exists(f):
        sys.exit(f"{f} not found. Copy this add-on into the lares-repro folder that already holds the "
                 "baselines2 add-on (scripts/eval_ext.py, lares/ext_models.py).")

# ------------------------------------------------------------------ checkpoints
NEED = {"lares_da": "main run", "waitk3_avg": "main run", "waitk5_avg": "baselines add-on", "waitk9_avg": "baselines add-on",
        "waitk3_6x6_avg": "baselines add-on", "full_avg": "baselines add-on", "compact_avg": "baselines add-on",
        "stacl_avg": "baselines2 add-on", "edgeformer_avg": "baselines2 add-on", "mobilenmt_avg": "baselines2 add-on",
        "dig_avg": "baselines2 add-on", "dig_policy": "baselines2 add-on"}
miss = [f"runs/{k}.pt  ({v})" for k, v in NEED.items() if not have(k)]
if miss:
    print("\nMISSING checkpoints (the systems that need them are skipped; copy them into runs/ and run again):\n  "
          + "\n  ".join(miss) + "\n")
DIG = ["--dig-policy", "runs/dig_policy.pt", "--dig-lambda", "0.1"]

# ------------------------------------------------------------------ 1. DiG-SST k = 13, 17
for k in ("13", "17"):
    tag = f"dig{k}"
    if not done(tag) and (a.dry or (have("dig_avg") and have("dig_policy"))):
        sh([PY, "scripts/eval_ext.py", "--name", f"DiG_k{k}", "--ckpt", "runs/dig_avg.pt", "--mode", "waitk", "--k", k, *DIG,
            "--n", "0", "--timing-n", "0", "--out", "results/sys"]); mark(tag)

# ------------------------------------------------------------------ 2. main-run outputs
MAIN = ["LARES", "LARES_conf", "LARES_offline", "WaitK3", "WaitK5", "WaitK9", "WaitK3_6x6", "Retrans", "Retrans_compact",
        "LARES_tau2", "LARES_tau5", "LARES_tau7"]
if a.main_results:
    for n in MAIN:
        s, t = os.path.join(a.main_results, n + ".json"), f"results/sys/{n}.json"
        if os.path.exists(s) and not os.path.exists(t):
            print("copy", s, "->", t)
            if not a.dry:
                shutil.copy(s, t)
lack = [n for n in MAIN if not os.path.exists(f"results/sys/{n}.json")]
if lack:
    print("\nNot in results/sys (no COMET/table row for them until copied; use --main-results):", ", ".join(lack), "\n")

# ------------------------------------------------------------------ 3. COMET
if not a.skip_comet:
    if not sh([PY, "scripts/comet_score.py"], must=False):
        print("COMET step failed - see EXT_INSTRUCTIONS.md, section 'COMET' (separate environment). Continuing.")

# ------------------------------------------------------------------ 4. timing, all systems on this machine
T = [("LARES", "lares_da", "stream", []), ("LARES_conf", "lares_da", "stream", ["--conf", "0.3", "--tau-max", "8", "--lookahead", "6"]),
     ("LARES_offline", "lares_da", "offline", []), ("WaitK3", "waitk3_avg", "waitk", ["--k", "3"]),
     ("WaitK5", "waitk5_avg", "waitk", ["--k", "5"]), ("WaitK9", "waitk9_avg", "waitk", ["--k", "9"]),
     ("WaitK3_6x6", "waitk3_6x6_avg", "waitk", ["--k", "3"]), ("Retrans", "full_avg", "retrans", []),
     ("Retrans_compact", "compact_avg", "retrans", []), ("STACL", "stacl_avg", "waitk", ["--k", "3"]),
     ("EdgeFormer_RT", "edgeformer_avg", "retrans", []), ("MobileNMT_RT", "mobilenmt_avg", "retrans", ["--int8"])]
T += [(f"DiG_k{k}", "dig_avg", "waitk", ["--k", k, *DIG]) for k in ("3", "5", "9", "13", "17")]
if not a.skip_timing:
    print("\nTIMING: close every other program and do not train on this machine until it finishes (~45 min).\n")
    for name, ck, mode, extra in T:
        if done("time_" + name) or not (a.dry or have(ck)):
            continue
        sh([PY, "scripts/eval_ext.py", "--name", name, "--ckpt", f"runs/{ck}.pt", "--mode", mode, *extra,
            "--n", a.timing_n, "--emer-n", "1", "--timing-n", a.timing_n, "--out", "results/timing_all"]); mark("time_" + name)

# ------------------------------------------------------------------ 5. versions
if not a.dry:
    v = {"python": platform.python_version(), "os": platform.platform()}
    for mod in ("torch", "sacrebleu", "nltk", "comet"):
        try:
            m = __import__(mod); v[mod] = getattr(m, "__version__", "?")
        except Exception:
            v[mod] = None
    try:
        import torch
        v["cuda"] = torch.version.cuda
        v["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    cpu = platform.processor()
    try:
        if os.name == "nt":
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True).stdout.strip()
            cpu = out or cpu
        else:
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip(); break
    except Exception:
        pass
    v["cpu"] = cpu
    json.dump(v, open("results/versions.json", "w", encoding="utf8"), indent=1)
    print("versions:", v)

# ------------------------------------------------------------------ 6. collect
sh([PY, "scripts/collect_pending.py"])
print("\nDONE. Send back lares_pending_results.zip")
