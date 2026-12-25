# LARES — pending runs for the Elsevier manuscript

One add-on, three scripts. They change no existing file.

| Script | Does |
|---|---|
| `scripts/run_pending.py` | runs everything below, resumable |
| `scripts/collect_pending.py` | builds the table, the values file and the two figures (called by `run_pending.py`) |
| `scripts/fill_paper.py` | writes the values into `main_elsevier.tex` (run by Pankaj, not on the GPU machine) |

## What it runs

| # | Run | Time (RTX 5060 Ti) | Replaces in the paper |
|---|---|---|---|
| 1 | DiG-SST at k = 13 and 17, full test set | ~25 min | the two orange DiG-SST rows, the DiG sentence in 5.1 |
| 2 | copies the main run's outputs into `results/sys` | seconds | (needed for 3) |
| 3 | COMET for wait-5, wait-9, 6+6, both re-translation rows, LARES tau = 2, 5, 7, DiG k = 13, 17 | ~20 min | orange COMET cells |
| 4 | timing of **all 17 systems on this one machine** (100 sentences each, one CPU thread) | ~45 min | every latency and AL_CA cell, Fig. 3a |
| 5 | software and hardware versions | seconds | PyTorch / CUDA / GPU / CPU / SacreBLEU in 2.4 and 4 |

## Setup — one folder with everything

Use the `lares-repro` folder on the machine that ran the **baselines2** add-on (it already has `scripts/eval_ext.py`,
`lares/ext_models.py`, `runs/dig_avg.pt`, `runs/dig_policy.pt`, STACL/EdgeFormer/MobileNMT checkpoints).

1. Copy `scripts/run_pending.py`, `scripts/collect_pending.py`, `scripts/fill_paper.py` into `lares-repro/scripts/`.
2. From the **other** machine (main run + first baselines add-on), copy into `lares-repro/runs/`:
   `lares_da.pt  waitk3_avg.pt  waitk5_avg.pt  waitk9_avg.pt  waitk3_6x6_avg.pt  full_avg.pt  compact_avg.pt`
3. Also from the other machine, copy its whole `results/sys` folder to, e.g., `C:\lares_main_sys`.

The script lists any checkpoint that is still missing and skips only the systems that need it.

## Run

```powershell
cd lares-repro
.\venv\Scripts\Activate.ps1
python scripts/run_pending.py --main-results C:\lares_main_sys
```

- During step 4 (timing) close other programs and do not train anything: timings are only comparable if the
  machine is otherwise idle.
- If it stops, run the same command again; finished steps are skipped.
- COMET: if `unbabel-comet` is not installed in this environment the step is skipped with a message. Install it in a
  separate environment as in `EXT_INSTRUCTIONS.md` (section COMET), activate that one and run
  `python scripts/comet_score.py`, then `python scripts/collect_pending.py` again.
- `python scripts/run_pending.py --dry` prints every command without running anything.

## Send back

**`lares_pending_results.zip`** — contains `PENDING_RESULTS.md`, `results/pending_values.json`, `results/versions.json`,
`results/comet.json`, the DiG k=13/17 outputs, all timing files, the two redrawn figures and the log.

## Filling the paper (Pankaj)

```bash
python scripts/fill_paper.py results/pending_values.json main_elsevier.tex
```

writes `main_elsevier_filled.tex`, replaces every orange table cell, sets all latency/AL_CA cells from the one-machine
timing, the versions, the DiG sentence and the figure file name, and prints what is left to check by hand
(latencies quoted in the prose, abstract and conclusion). Copy `figures/fig3b_latency_distribution.png` and
`figures/figR_quality_lag.pdf` next to the .tex. Before submission `grep -n '\\est{' main_elsevier_filled.tex`
must print only the comment lines at the top.

**Read the DiG-SST k=13 row first.** If it is level with or better than default LARES (27.6 BLEU, AL 2.84) at equal
or lower lag, the RQ1 claim in the abstract, Section 5.1 and the conclusion must be rewritten.
