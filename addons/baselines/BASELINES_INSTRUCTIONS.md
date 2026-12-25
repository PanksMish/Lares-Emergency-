# Extra baselines — add-on for the LARES run

Three new scripts. They do not replace or modify any file of the package that is already running.

## Install

Copy the three files from this add-on's `scripts/` folder into the existing `lares-repro/scripts/` folder:

```
scripts/run_baselines.py
scripts/train_baselines.py
scripts/report_baselines.py
```

## Run (after the main run has finished, same folder, same Python environment)

```powershell
cd lares-repro
.\venv\Scripts\Activate.ps1
python scripts/run_baselines.py
```

Do not start it while `run_gpu.py` is still training: both would share the GPU and slow each other down.
If it is interrupted, run the same command again; finished stages are skipped and training resumes.

## What it trains and evaluates

| Baseline | Model | Evaluated as |
|---|---|---|
| Wait-5, Wait-9 | one wait-k model per lag (3+3 layers, d=512) | wait-k, greedy |
| Multipath wait-k (Elbayad et al., 2020) | one model, lag sampled per batch | wait-k at k = 1, 3, 5, 7, 9 |
| Wait-3, 6+6 layers | larger wait-k Transformer | wait-3 |
| Offline + re-translation | full-sentence model, re-run on every 2-token chunk | flicker rate is measured |
| Compact offline + re-translation | 2+2 layers, d=256 (about 5M parameters) | flicker rate is measured |
| LARES at lag bounds 2, 5, 7 | no training; uses `runs/lares_da.pt` from the main run | streaming |

Six models are trained, 50 epochs each, with the same data, batch size, learning rate and dropout as the
main run, so expect roughly three times the main run's duration. The wait-3 baseline and LARES itself come
from the main run and are picked up automatically. If the main run was started with `--ablation`, the
offline model already exists and is reused.

## Output

- `BASELINES_RESULTS.md` — one table with every system: BLEU with 95% CI, METEOR, TER, AL, AP, AL_CA, latency, flicker, emergency-subset BLEU, p-value against LARES
- `figures/fig_quality_latency.png/.pdf` — BLEU against average lagging
- **`lares_baselines_results.zip`** — send this back

## Notes

- The re-translation rows are generic offline models, not EdgeFormer or MobileNMT; label them accordingly.
- Tested end to end on CPU with a tiny budget against the same code version as the main package; not yet run on a GPU.
