# LARES-D: attempt to beat DiG-SST (add-on; changes no existing file)

## What it tries

| Change | Why |
|---|---|
| **Prefix-to-full fine-tuning** of LARES (8 epochs from `lares_da.pt`) | DiG-SST's training objective; teaches the model to anticipate the rest of the sentence |
| **LARES-D commitment**: write a token when the proposals *agree* across reads **or** a learned predictor says it will not change, within a lag bound; read **one** source token at a time (LARES reads two) | combines LARES's agreement rule with DiG-SST's divergence rule; lowers lag without guessing |
| Ablations: agreement only, divergence only, prefix-to-full with the original LARES decoder | shows where any gain comes from |

All settings are chosen on the **validation set**; the test set is run **once** with the chosen settings.
DiG-SST is in the same tuning grid and is extended to k = 21, 25 on the test set.

## Setup

Same `lares-repro` folder and **same PC** that ran `run_pending.py` (it already has `runs/lares_da.pt`,
`runs/dig_avg.pt`, `runs/dig_policy.pt` and the baselines2 add-on).

1. Copy `lares/lares_d.py` into `lares-repro/lares/`.
2. Copy the five files in `scripts/` into `lares-repro/scripts/`.

## Run

```powershell
cd lares-repro
.\venv\Scripts\Activate.ps1
python scripts/run_lares_d.py
```

About 2.5 h on the RTX 3060: fine-tuning ~20 min, two predictors ~15 min, validation grid ~1.5 h, test + timing ~20 min.
`--quick` uses a small grid (~1 h). Resumable: if it stops, run the same command again.
During the timing step close other programs and do not train anything on the PC.
If COMET is in a separate environment: activate it, `python scripts/comet_score.py`, then `python scripts/report_lares_d.py`.

## Send back

`lares_d_results.zip` (results table, validation grid, selected settings, system outputs, timings, figure, log).

## Reading the result

`LARES_D_RESULTS.md` ends with the systems that are **significantly better than DiG-SST at matched lag on the test
set**. If that list is empty, LARES-D did not beat DiG-SST, and the paper reports it as it is.
