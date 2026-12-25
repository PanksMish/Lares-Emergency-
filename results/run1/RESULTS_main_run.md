# Reproduction results

## Table 3 analogue — IWSLT'14 TED De→En test (random sample, lower-cased SacreBLEU 13a)

| System | BLEU [95% CI] | METEOR | TER | chrF | Latency ms/sent | Params M | FP32 / FP16 MB | AL | AP | AL_CA ms | FR % | p vs LARES |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Wait-3, unidirectional encoder (STACL / SimulEval analogue) | 22.2 [20.7, 23.7] | 52.1 | 67.4 | 45.4 | 50 | 8.2 | 31.3 / 15.6 | 1.73 | 0.62 | 401 | 0.0 | 0.0001 |
| LARES (streaming) | 24.6 [23.1, 26.2] | 54.4 | 61.3 | 48.4 | 294 | 8.2 | 31.3 / 15.6 | 2.98 | 0.66 | 815 | 0.0 | – |
| LARES (offline) | 27.1 [25.6, 28.7] | 56.5 | 58.5 | 50.3 | 78 | 8.2 | 31.3 / 15.6 | 22.98 | 1.00 | 5678 | 0.0 | 1.0000 |
| LARES without domain adaptation | 24.3 [22.8, 25.8] | 54.4 | 60.5 | 48.3 | – | 8.2 | 31.3 / 15.6 | 2.92 | 0.66 | – | 0.0 | 0.1264 |

n = 600 sentences. Latency: one sentence at a time, single thread, on this host's x86 CPU.

### Values reported in the manuscript (Table 3)

| System | BLEU | METEOR | TER | Latency ms | AL | AP | AL_CA ms |
|---|---|---|---|---|---|---|---|
| STACL | 25.2 | 41.6 | 61.5 | 350 | 4.2 | 0.68 | 1225 |
| SimulEval | 23.5 | 38.8 | 64.2 | 400 | 3.8 | 0.67 | 1150 |
| EdgeFormer | 29.8 | 49.1 | 57.8 | 210 | 2.9 | 0.62 | 830 |
| MobileNMT | 19.4 | 32.0 | 70.3 | 104 | 1.5 | 0.55 | 430 |
| DiG-SST | 31.8 | 52.6 | 54.1 | 230 | 2.7 | 0.61 | 790 |
| LARES (streaming) | 35.6 | 58.4 | 49.6 | 170 | 2.1 | 0.58 | 610 |
| LARES (offline) | 37.4 | 60.1 | 47.9 | 120 | 21.4 | 1.0 | 5410 |

## Table 6 analogue — emergency-register subset of the test set (keyword-matched sentences)

| System | BLEU [95% CI] | METEOR | TER | p vs LARES |
|---|---|---|---|---|
| Wait-3, unidirectional encoder (STACL / SimulEval analogue) | 17.8 [16.1, 19.5] | 46.1 | 72.5 | 0.0001 |
| LARES (streaming) | 22.1 [20.4, 23.8] | 53.1 | 63.3 | – |
| LARES (offline) | 25.2 [23.4, 27.1] | 55.6 | 60.6 | 1.0000 |
| LARES without domain adaptation | 21.4 [19.8, 23.0] | 51.7 | 63.6 | 0.0634 |

n = 308 sentences.

## Hand-written emergency phrases (40 pairs, data/emergency_phrases.tsv)

| System | BLEU | METEOR | AL |
|---|---|---|---|
| Wait-3, unidirectional encoder (STACL / SimulEval analogue) | 44.2 | 71.9 | 2.85 |
| LARES (streaming) | 45.3 | 71.0 | 3.41 |
| LARES (offline) | 46.5 | 72.1 | 7.30 |

## Ablation (Fig. 3c analogue), cumulative

| Stage | BLEU [95% CI] | Δ | AL | paper BLEU |
|---|---|---|---|---|
| Base: wait-3 | 22.2 [20.7, 23.7] |  | 1.73 | 24.1 |
| + joint loss (LARES) | 24.6 [23.1, 26.2] | +2.4 | 2.98 | 35.6 |

### Leave-one-out / controls

| Variant | BLEU | Δ vs LARES |
|---|---|---|
| LARES without domain adaptation | 24.3 | -0.3 |

## Classification head (vs keyword-derived labels; no human labels available)

- natural distribution (random test sample): accuracy 96.5%, macro-F1 58.2%
- class-balanced subset (30 per class): accuracy 76.7%, macro-F1 78.1%
- per-class recall (all evaluated sentences): Medical 72%, Fire 77%, Disaster 83%, Police 57%, Neutral 97%
- paper: 91.3% accuracy vs keyword labels; 88.8% accuracy / macro-F1 vs human labels

## Example outputs (Table 4 analogue)

| Source | Wait-3 | LARES | Reference |
|---|---|---|---|
| es gibt ein feuer in berlin . | there's a fire in berlin. | there's a fire in berlin. | there is a fire in berlin. |
| wir haben ein gasleck im gebäude . | we have a gas leaf in the building. | we have a gasleck in the building. | we have a gas leak in the building. |
| bitte verlassen sie sofort das gebäude . | please leave that building. | please leave the building immediately. | please leave the building immediately. |
| rufen sie einen krankenwagen . | call a hospital. | do you call a hospital. | call an ambulance. |
| wir brauchen sofort einen arzt . | we need a doctor immediately. | we need a doctor immediately. | we need a doctor immediately. |
| die polizei ist auf dem weg . | the police is on the way. | the police is on the way. | the police are on their way. |
| bleiben sie ruhig und folgen sie den anweisungen . | stay quiet and follow the consequences. | stay quiet and follow the instructions. | stay calm and follow the instructions. |
| das wasser steigt sehr schnell . | the water is going to get very quickly. | the water goes very quickly. | the water is rising very fast. |
