# Re-implemented baselines of the accepted manuscript (STACL, EdgeFormer, MobileNMT, DiG-SST)

Seven new files. Nothing in the existing package is changed or overwritten.

## 1. Install

Copy into the existing `lares-repro` folder:

```
lares/ext_models.py
scripts/run_ext.py   scripts/train_ext.py   scripts/train_dig_policy.py
scripts/eval_ext.py  scripts/comet_score.py scripts/report_ext.py
```

## 2. So that every system ends up in one table, with latency from one machine

Before running, put the earlier outputs into this folder (skip whatever is already there):

- `results/sys/*.json` from `lares_results.zip` and the newer `lares_baselines_results.zip` -> `results/sys/`
- checkpoints from `lares_current_models.zip` -> `runs/`: `lares_da.pt`, `waitk3_avg.pt`, `waitk5_avg.pt`,
  `waitk9_avg.pt`, `waitk3_6x6_avg.pt`, `full_avg.pt`, `compact_avg.pt`

The script then re-times every system on this machine. Without the checkpoints, the old systems simply show no
latency; nothing fails.

## 3. Run

```powershell
cd lares-repro
.\venv\Scripts\Activate.ps1
python scripts/run_ext.py
```

Re-running the same command resumes after an interruption. Keep the PC awake.

| Step | What | Rough time on an RTX 5060 Ti |
|---|---|---|
| STACL | wait-3, Transformer-base (6+6, d 512, FFN 2048, 8 heads, 49.6M params) | about 2 h |
| EdgeFormer | 12+2 layers, shared FFN/attention groups, interleaved decoder, Adapter-LA r=32 (14.7M) | about 1.5 h |
| MobileNMT | 10 MB config: 12+2 layers, d 256, FFN 512 (10.6M); INT8 at test time | about 1 h |
| DiG-SST (text) | 3+3 model on full + prefix-to-full pairs, then the divergence predictor (4,000 steps) | about 1.2 h |
| Evaluation | full test set; MobileNMT runs INT8 on the CPU (slowest part) | 1-2 h |
| Timing | 100 sentences per system, one CPU thread, all systems | about 30 min |

On an RTX 3050 (6 GB) expect two to three times longer. If it stops with `CUDA out of memory`, change both
`"4096"` in `scripts/run_ext.py` to `"2048"` and run again.

## 4. COMET (optional, needs internet)

Use a separate environment so COMET cannot change the PyTorch used for training:

```powershell
python -m venv comet-env
.\comet-env\Scripts\Activate.ps1
pip install unbabel-comet sacremoses
python scripts/comet_score.py
.\venv\Scripts\Activate.ps1
python scripts/report_ext.py
```

## 5. Send back

`lares_ext_results.zip` (table `EXT_RESULTS.md`, per-sentence outputs, timing files, logs, figure).

## 6. What these baselines are, and how to describe them

All are re-implementations from the papers' descriptions, trained by us on the same data, vocabulary and recipe as
every other system (50 epochs, no sequence-level knowledge distillation). They are not the authors' released models,
and their numbers will not reproduce the accepted manuscript's values; report what comes out.

- **STACL:** wait-k with a unidirectional encoder at Transformer-base size, k = 3.
- **SimulEval row:** the existing 6+6 wait-3 model (`WaitK3_6x6`), which has the Fairseq `waitk_transformer`
  IWSLT configuration the manuscript describes.
- **EdgeFormer:** 12-layer encoder, 2-layer decoder, d = 512; two encoder FFN groups of width 2048 (each used by 6
  layers); four attention parameter groups shared by encoder and decoder; interleaved decoder with lightweight
  FFNs (d/4) shared by both decoder layers; Adapter-LA (LoRA, rank 32, on W_Q and W_V) in the encoder. Run with the
  0.5 s (two-token) chunk wrapper, i.e. re-translation.
- **MobileNMT:** the paper's 10 MB configuration as a standard Transformer, dynamically quantised to INT8 for
  testing, run with the same chunk wrapper. The original's custom INT8 inference engine is not reproduced.
- **DiG-SST (text variant):** speech front end replaced by the text encoder; trained on full and prefix-to-full
  pairs; a 3-layer attention predictor over the frozen decoder states regresses 1 - cos(next-word distribution
  with full source, with source prefix); inference writes when the prediction is below lambda = 0.1 or the wait-k
  bound is reached, with k = 3, 5, 9. One token is read per step; greedy decoding.
