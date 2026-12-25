# Policy tuning on the validation set (first 3000 sentences)

BLEU (SacreBLEU, lower-cased) and token-level AL from this script; use only to compare rows of this table.
vs DiG = BLEU minus the DiG-SST frontier interpolated at the same AL.

| model | policy | lam | n | k | BLEU | AL | vs DiG |
|---|---|---|---|---|---|---|---|
| DiGmodel | agree | - | 1 | 7 | 31.08 | 2.66 | -1.12 |
| DiGmodel | agree | - | 1 | 9 | 31.41 | 2.77 | -0.79 |
| DiGmodel | agree | - | 1 | 13 | 31.46 | 2.79 | -0.75 |
| DiGmodel | agree | - | 1 | 21 | 31.50 | 2.81 | -0.70 |
| DiGmodel | agree | - | 1 | 17 | 31.48 | 2.81 | -0.73 |
| DiGmodel | agree | - | 2 | 7 | 32.51 | 5.01 | +0.31 |
| DiGmodel | agree | - | 2 | 9 | 33.16 | 5.94 | +0.95 |
| DiGmodel | agree | - | 2 | 13 | 33.66 | 7.15 | +1.45 |
| DiGmodel | agree | - | 2 | 17 | 33.81 | 7.76 | +1.61 |
| DiGmodel | agree | - | 2 | 21 | 33.94 | 8.05 | +1.74 |
| DiGmodel | dig | 0.2 | 1 | 7 | 29.16 | 1.38 | -1.68 |
| DiGmodel | dig | 0.2 | 1 | 9 | 29.44 | 1.54 | -1.40 |
| DiGmodel | dig | 0.2 | 1 | 13 | 29.96 | 1.71 | -0.88 |
| DiGmodel | dig | 0.2 | 1 | 17 | 30.05 | 1.79 | -0.78 |
| DiGmodel | dig | 0.2 | 1 | 21 | 30.09 | 1.83 | -0.75 |
| DiGmodel | dig | 0.1 | 1 | 7 | 30.84 | 1.85 | +0.00 |
| DiGmodel | dig | 0.1 | 1 | 9 | 31.31 | 2.10 | +0.00 |
| DiGmodel | dig | 0.1 | 1 | 13 | 31.89 | 2.32 | +0.00 |
| DiGmodel | dig | 0.1 | 1 | 17 | 32.12 | 2.44 | +0.00 |
| DiGmodel | dig | 0.05 | 1 | 7 | 31.64 | 2.50 | -0.55 |
| DiGmodel | dig | 0.1 | 1 | 21 | 32.21 | 2.50 | +0.00 |
| DiGmodel | dig | 0.05 | 1 | 9 | 32.29 | 2.86 | +0.08 |
| DiGmodel | dig | 0.05 | 1 | 13 | 32.90 | 3.25 | +0.69 |
| DiGmodel | dig | 0.05 | 1 | 17 | 33.06 | 3.44 | +0.85 |
| DiGmodel | dig | 0.05 | 1 | 21 | 33.18 | 3.53 | +0.97 |
| DiGmodel | hybrid | 0.2 | 1 | 7 | 23.73 | -0.17 | -7.11 |
| DiGmodel | hybrid | 0.2 | 1 | 9 | 23.79 | -0.15 | -7.05 |
| DiGmodel | hybrid | 0.2 | 1 | 17 | 23.81 | -0.14 | -7.03 |
| DiGmodel | hybrid | 0.2 | 1 | 13 | 23.81 | -0.14 | -7.03 |
| DiGmodel | hybrid | 0.2 | 1 | 21 | 23.80 | -0.14 | -7.03 |
| DiGmodel | hybrid | 0.1 | 1 | 7 | 26.35 | 0.40 | -4.49 |
| DiGmodel | hybrid | 0.1 | 1 | 9 | 26.43 | 0.43 | -4.41 |
| DiGmodel | hybrid | 0.1 | 1 | 21 | 26.46 | 0.44 | -4.38 |
| DiGmodel | hybrid | 0.1 | 1 | 17 | 26.46 | 0.44 | -4.38 |
| DiGmodel | hybrid | 0.1 | 1 | 13 | 26.47 | 0.45 | -4.36 |
| DiGmodel | hybrid | 0.05 | 1 | 7 | 27.90 | 0.92 | -2.93 |
| DiGmodel | hybrid | 0.05 | 1 | 9 | 27.91 | 0.92 | -2.93 |
| DiGmodel | hybrid | 0.05 | 1 | 13 | 27.98 | 0.93 | -2.86 |
| DiGmodel | hybrid | 0.05 | 1 | 17 | 27.97 | 0.93 | -2.87 |
| DiGmodel | hybrid | 0.05 | 1 | 21 | 27.97 | 0.94 | -2.87 |
| LARES | agree | - | 1 | 7 | 32.07 | 3.33 | -0.13 |
| LARES | agree | - | 1 | 9 | 32.28 | 3.40 | +0.07 |
| LARES | agree | - | 1 | 17 | 32.43 | 3.41 | +0.22 |
| LARES | agree | - | 1 | 21 | 32.42 | 3.41 | +0.21 |
| LARES | agree | - | 1 | 13 | 32.40 | 3.42 | +0.20 |
| LARES | agree | - | 2 | 7 | 32.80 | 5.32 | +0.59 |
| LARES | agree | - | 2 | 9 | 33.41 | 6.20 | +1.20 |
| LARES | agree | - | 2 | 13 | 33.77 | 7.34 | +1.57 |
| LARES | agree | - | 2 | 17 | 34.02 | 7.92 | +1.81 |
| LARES | agree | - | 2 | 21 | 34.02 | 8.21 | +1.81 |
| LARES | dig | 0.2 | 1 | 7 | 30.68 | 1.97 | -0.40 |
| LARES | dig | 0.2 | 1 | 9 | 30.95 | 2.09 | -0.34 |
| LARES | dig | 0.2 | 1 | 13 | 31.23 | 2.18 | -0.29 |
| LARES | dig | 0.2 | 1 | 17 | 31.31 | 2.23 | -0.35 |
| LARES | dig | 0.2 | 1 | 21 | 31.32 | 2.26 | -0.40 |
| LARES | dig | 0.1 | 1 | 7 | 31.59 | 2.40 | -0.45 |
| LARES | dig | 0.1 | 1 | 9 | 31.87 | 2.55 | -0.34 |
| LARES | dig | 0.1 | 1 | 13 | 32.42 | 2.71 | +0.21 |
| LARES | dig | 0.1 | 1 | 17 | 32.53 | 2.78 | +0.33 |
| LARES | dig | 0.1 | 1 | 21 | 32.50 | 2.81 | +0.30 |
| LARES | dig | 0.05 | 1 | 7 | 32.28 | 2.99 | +0.08 |
| LARES | dig | 0.05 | 1 | 9 | 32.79 | 3.21 | +0.59 |
| LARES | dig | 0.05 | 1 | 13 | 33.33 | 3.47 | +1.12 |
| LARES | dig | 0.05 | 1 | 17 | 33.42 | 3.57 | +1.22 |
| LARES | dig | 0.05 | 1 | 21 | 33.44 | 3.64 | +1.24 |
| LARES | hybrid | 0.2 | 1 | 13 | 30.08 | 1.64 | -0.76 |
| LARES | hybrid | 0.2 | 1 | 17 | 30.09 | 1.64 | -0.75 |
| LARES | hybrid | 0.2 | 1 | 21 | 30.09 | 1.64 | -0.75 |
| LARES | hybrid | 0.2 | 1 | 9 | 29.97 | 1.64 | -0.87 |
| LARES | hybrid | 0.2 | 1 | 7 | 29.81 | 1.65 | -1.03 |
| LARES | hybrid | 0.1 | 1 | 21 | 30.98 | 1.95 | -0.05 |
| LARES | hybrid | 0.1 | 1 | 13 | 30.98 | 1.95 | -0.04 |
| LARES | hybrid | 0.1 | 1 | 17 | 30.98 | 1.95 | -0.05 |
| LARES | hybrid | 0.1 | 1 | 9 | 30.89 | 1.96 | -0.16 |
| LARES | hybrid | 0.1 | 1 | 7 | 30.84 | 1.96 | -0.22 |
| LARES | hybrid | 0.05 | 1 | 21 | 31.54 | 2.26 | -0.18 |
| LARES | hybrid | 0.05 | 1 | 17 | 31.55 | 2.26 | -0.18 |
| LARES | hybrid | 0.05 | 1 | 7 | 31.39 | 2.26 | -0.34 |
| LARES | hybrid | 0.05 | 1 | 13 | 31.53 | 2.26 | -0.21 |
| LARES | hybrid | 0.05 | 1 | 9 | 31.48 | 2.28 | -0.29 |
| LARES_PF | agree | - | 1 | 7 | 30.69 | 2.69 | -1.51 |
| LARES_PF | agree | - | 1 | 9 | 30.96 | 2.79 | -1.25 |
| LARES_PF | agree | - | 1 | 13 | 31.14 | 2.86 | -1.07 |
| LARES_PF | agree | - | 1 | 21 | 31.20 | 2.88 | -1.00 |
| LARES_PF | agree | - | 1 | 17 | 31.19 | 2.89 | -1.01 |
| LARES_PF | agree | - | 2 | 7 | 32.20 | 4.96 | -0.00 |
| LARES_PF | agree | - | 2 | 9 | 33.09 | 5.96 | +0.88 |
| LARES_PF | agree | - | 2 | 13 | 33.73 | 7.14 | +1.53 |
| LARES_PF | agree | - | 2 | 17 | 33.92 | 7.75 | +1.72 |
| LARES_PF | agree | - | 2 | 21 | 34.07 | 8.07 | +1.87 |
| LARES_PF | dig | 0.2 | 1 | 7 | 28.95 | 1.53 | -1.89 |
| LARES_PF | dig | 0.2 | 1 | 9 | 29.46 | 1.72 | -1.37 |
| LARES_PF | dig | 0.2 | 1 | 13 | 29.90 | 1.88 | -1.01 |
| LARES_PF | dig | 0.2 | 1 | 17 | 29.96 | 1.96 | -1.08 |
| LARES_PF | dig | 0.2 | 1 | 21 | 29.98 | 1.99 | -1.12 |
| LARES_PF | dig | 0.1 | 1 | 7 | 30.59 | 2.06 | -0.64 |
| LARES_PF | dig | 0.1 | 1 | 9 | 31.16 | 2.28 | -0.62 |
| LARES_PF | dig | 0.1 | 1 | 13 | 31.76 | 2.58 | -0.45 |
| LARES_PF | dig | 0.05 | 1 | 7 | 31.39 | 2.63 | -0.82 |
| LARES_PF | dig | 0.1 | 1 | 17 | 31.89 | 2.66 | -0.31 |
| LARES_PF | dig | 0.1 | 1 | 21 | 31.91 | 2.72 | -0.30 |
| LARES_PF | dig | 0.05 | 1 | 9 | 32.05 | 2.99 | -0.15 |
| LARES_PF | dig | 0.05 | 1 | 13 | 32.73 | 3.42 | +0.53 |
| LARES_PF | dig | 0.05 | 1 | 17 | 32.93 | 3.64 | +0.73 |
| LARES_PF | dig | 0.05 | 1 | 21 | 33.01 | 3.75 | +0.81 |
| LARES_PF | hybrid | 0.2 | 1 | 7 | 23.31 | 0.21 | -7.53 |
| LARES_PF | hybrid | 0.2 | 1 | 9 | 23.35 | 0.21 | -7.49 |
| LARES_PF | hybrid | 0.2 | 1 | 17 | 23.39 | 0.22 | -7.45 |
| LARES_PF | hybrid | 0.2 | 1 | 21 | 23.39 | 0.22 | -7.45 |
| LARES_PF | hybrid | 0.2 | 1 | 13 | 23.38 | 0.22 | -7.46 |
| LARES_PF | hybrid | 0.1 | 1 | 9 | 26.15 | 0.72 | -4.69 |
| LARES_PF | hybrid | 0.1 | 1 | 7 | 26.06 | 0.72 | -4.78 |
| LARES_PF | hybrid | 0.1 | 1 | 21 | 26.15 | 0.74 | -4.69 |
| LARES_PF | hybrid | 0.1 | 1 | 13 | 26.14 | 0.74 | -4.70 |
| LARES_PF | hybrid | 0.1 | 1 | 17 | 26.15 | 0.74 | -4.69 |
| LARES_PF | hybrid | 0.05 | 1 | 7 | 27.67 | 1.11 | -3.17 |
| LARES_PF | hybrid | 0.05 | 1 | 9 | 27.81 | 1.16 | -3.03 |
| LARES_PF | hybrid | 0.05 | 1 | 13 | 27.86 | 1.16 | -2.98 |
| LARES_PF | hybrid | 0.05 | 1 | 17 | 27.87 | 1.16 | -2.97 |
| LARES_PF | hybrid | 0.05 | 1 | 21 | 27.87 | 1.17 | -2.97 |

## Selected for the test set

- LD_LARES_dig_k13_l0.1: valid BLEU 32.42 at AL 2.71 (+0.21 vs DiG)
- LD_LARES_dig_k17_l0.1: valid BLEU 32.53 at AL 2.78 (+0.33 vs DiG)
- LD_LARES_agree_k21_n2: valid BLEU 34.02 at AL 8.21 (+1.81 vs DiG)
- LD_LARES_dig_k21_l0.05: valid BLEU 33.44 at AL 3.64 (+1.24 vs DiG)
- LD_LARES_hybrid_k13_l0.1: valid BLEU 30.98 at AL 1.95 (-0.04 vs DiG)
- LD_LARES_PF_agree_k21_n2: valid BLEU 34.07 at AL 8.07 (+1.87 vs DiG)
- LD_LARES_PF_dig_k21_l0.05: valid BLEU 33.01 at AL 3.75 (+0.81 vs DiG)
- LD_LARES_PF_hybrid_k21_l0.05: valid BLEU 27.87 at AL 1.17 (-2.97 vs DiG)

Beats DiG-SST on validation at matched lag: YES (2 settings)
