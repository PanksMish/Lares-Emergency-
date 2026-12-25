# Comparison with the re-implemented baselines of the accepted manuscript

IWSLT'14 De-En test, 6750 sentences, lower-cased. p: paired bootstrap (10,000) probability that LARES (lag bound 3) is not better in BLEU. Latency and AL_CA: one sentence at a time, one CPU thread, all on the machine that ran run_ext.py ('-' = not timed there). Size: FP32, INT8 for MobileNMT.

| System | Params M | Size MB | BLEU [95% CI] | METEOR | COMET | TER | AL | AP | AL_CA ms | ms/sent | Flicker % | Emerg. BLEU | p vs LARES |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| STACL (wait-3, Transformer-base 6+6) | 49.6 | 189.2 | 25.4 [24.9, 25.9] | 55.5 | 0.720 | 64.5 | 1.54 | 0.61 | 445 | 346 | 0.0 | 20.2 | 0.0001 |
| Wait-3, 3+3 | 21.2 | 81.0 | 24.4 [23.9, 24.9] | 54.5 | 0.705 | 65.1 | 1.44 | 0.61 | - | - | 0.0 | 19.9 | 0.0001 |
| EdgeFormer (re-impl.) + 0.5 s chunk wrapper | 14.7 | 56.0 | 32.5 [32.0, 33.0] | 62.5 | 0.783 | 51.6 | 10.14 | 0.84 | 2932 | 3336 | 91.2 | 30.5 | 1.0000 |
| MobileNMT-10MB (re-impl., INT8) + 0.5 s chunk wrapper | 10.6 | 17.8 | 29.6 [29.1, 30.1] | 60.1 | 0.753 | 54.0 | 7.51 | 0.78 | 2096 | 2789 | 91.9 | 27.0 | 1.0000 |
| DiG-SST text variant, k=3, lambda=0.1 | 21.2 | 81.0 | 23.8 [23.3, 24.2] | 54.5 | 0.703 | 64.6 | 0.95 | 0.55 | - | - | 0.0 | 21.7 | 0.0001 |
| DiG-SST text variant, k=5, lambda=0.1 | 21.2 | 81.0 | 25.4 [24.9, 25.8] | 56.3 | 0.723 | 61.2 | 1.45 | 0.57 | 478 | 1157 | 0.0 | 23.0 | 0.0001 |
| DiG-SST text variant, k=9, lambda=0.1 | 21.2 | 81.0 | 27.0 [26.6, 27.5] | 57.8 | 0.738 | 58.4 | 2.06 | 0.59 | - | - | 0.0 | 24.9 | 0.0002 |
| LARES, lag bound 3 | 21.2 | 81.0 | 27.6 [27.1, 28.0] | 58.7 | 0.737 | 57.5 | 2.84 | 0.65 | - | - | 0.0 | 25.2 | - |
| LARES + confidence gate | 21.2 | 81.0 | 28.0 [27.6, 28.5] | 59.0 | 0.743 | 57.3 | 2.74 | 0.63 | - | - | 0.0 | 25.2 | 1.0000 |
| EdgeFormer (re-impl.), offline | 14.7 | 56.0 | 32.5 [32.0, 33.0] | 62.5 | 0.783 | 51.6 | 22.98 | 1.00 | - | - | 0.0 | 30.5 | 1.0000 |
| MobileNMT-10MB (re-impl., INT8), offline | 10.6 | 17.8 | 29.6 [29.2, 30.1] | 60.1 | 0.754 | 54.0 | 22.98 | 1.00 | - | - | 0.0 | 27.0 | 1.0000 |
| LARES, offline | 21.2 | 81.0 | 31.3 [30.8, 31.8] | 61.5 | 0.772 | 53.3 | 22.98 | 1.00 | - | - | 0.0 | 29.0 | 1.0000 |

## Accepted manuscript vs this run

| Accepted-manuscript row | BLEU acc. / now | METEOR acc. / now | TER acc. / now | ms acc. / now | AL acc. / now |
|---|---|---|---|---|---|
| STACL (STACL) | 25.2 / 25.4 | 41.6 / 55.5 | 61.5 / 64.5 | 350 / 346 | 4.2 / 1.54 |
| EdgeFormer (EdgeFormer_RT) | 29.8 / 32.5 | 49.1 / 62.5 | 57.8 / 51.6 | 210 / 3336 | 2.9 / 10.14 |
| MobileNMT (MobileNMT_RT) | 19.4 / 29.6 | 32.0 / 60.1 | 70.3 / 54.0 | 104 / 2789 | 1.5 / 7.51 |
| DiG-SST (DiG_k5) | 31.8 / 25.4 | 52.6 / 56.3 | 54.1 / 61.2 | 230 / 1157 | 2.7 / 1.45 |
| LARES (streaming) (LARES) | 35.6 / 27.6 | 58.4 / 58.7 | 49.6 / 57.5 | 170 / - | 2.1 / 2.84 |
| LARES (offline) (LARES_offline) | 37.4 / 31.3 | 60.1 / 61.5 | 47.9 / 53.3 | 120 / - | 21.4 / 22.98 |
