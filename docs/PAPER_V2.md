# Paper v2 (Elsevier manuscript, Dec 2026): code and results

This branch holds the code and outputs behind the revised manuscript
*Sequence-to-Sequence Models for Low-Latency Machine Translation in Emergency Communications* (LARES and LARES-D).

**Status:** the add-ons and all run outputs are here. The core package they extend (`lares-repro`:
`lares/data.py, model.py, decode.py, metrics.py`, `scripts/train.py, evaluate.py, run_gpu.py`) will be added in
`core/` — it is not yet in this branch, so the add-ons cannot run from this branch alone yet.
The November code on `main` is an earlier, separate implementation and was not used for these results.

## Layout

| Path | Contents |
|---|---|
| `addons/baselines/` | wait-5/9, wait-3 6+6, offline and compact re-translation, LARES tau sweep |
| `addons/baselines2/` | re-implemented STACL, EdgeFormer, MobileNMT, DiG-SST (text) + divergence predictor, COMET scoring |
| `addons/pending/` | DiG-SST k=13/17, COMET for all systems, one-machine timing, `fill_paper.py` |
| `addons/lares_d/` | LARES-D (learned divergence commitment), prefix-to-full fine-tuning, validation tuning, test report, `run_dig_extra.py` |
| `results/run1/` | summary tables of the first full run (all systems) |
| `results/run2/` | second, independent run on one machine: system outputs (`sys/*.json`: ids, hypotheses, references, AL/AP, emission times), timing (`timing/`), COMET, validation grid, selected settings, training/evaluation logs, software versions |

## Manuscript table/figure -> source

| Manuscript | Source |
|---|---|
| Table 3 (main results), run-2 rows | `results/run2/PENDING_RESULTS.md`, `results/run2/LARES_D_RESULTS.md` |
| Table 3, rows marked with a double dagger | `results/run1/` |
| LARES-D selection (validation) | `results/run2/tune_valid.md`, `selected.json` |
| Fig. quality vs lag, BLEU CI | `results/run2/sys/*.json` |
| Fig. latency distribution | `results/run2/timing/*.json` |
| Emergency-register subset | `emergency` ids inside each `results/run2/sys/*.json` |

Model checkpoints (~10 GB) are not in git; they will be linked from a release.

## Data

IWSLT'14 De-En (tokenized fairseq split: 160,239 / 7,283 / 6,750 sentences, 10k joint BPE), obtained from
`NiuTrans/NiuTrans.NMT` (`sample/train/iwslt14.tokenized.de-en.tar.gz`). Not redistributed here.
