# Project 2 Experiment Summary

| Model | Overall | Easy | Medium | Hard | Invalid |
|---|---:|---:|---:|---:|---:|
| Frozen Base (0 params) | 46.67% | 95.00% | 42.00% | 3.00% | 2 |
| GRPO Baseline (qv8, 541k) | 48.00% | 97.00% | 44.00% | 3.00% | 0 |
| SFT-1ep full (qkvo7, 946k) | 96.67% | 100.00% | 99.00% | 91.00% | 0 |
| SFT-1ep+GRPO (full, 946k) | 97.67% | 100.00% | 99.00% | 94.00% | 0 |
| SFT-1ep qvmlp2 (full, 965k) | 97.00% | 100.00% | 100.00% | 91.00% | 0 |
| SFT-1ep two_step (qkvo7, 946k) | 98.00% | 100.00% | 100.00% | 94.00% | 0 |
| Final SFT+GRPO (two_step, 946k) | 98.33% | 100.00% | 100.00% | 95.00% | 0 |

## Representative Successes (Base/Baseline Wrong -> Final Model Correct)

- **validation_0003 (hard)** `66 * 78 - 26` = `5122`
  - Base: `FINAL: 502` | GRPO Baseline: `FINAL: 5024`
  - Final: `66 * 70 = 4620 / 66 * 8 = 528 / 4620 + 528 = 5148 / 5148 - 26 = 5122 / FINAL: 5122`
- **validation_0004 (medium)** `50 + 8 * 9` = `122`
  - Base: `FINAL: 63` | GRPO Baseline: `FINAL: 63`
  - Final: `8 * 9 = 72 / 50 + 72 = 122 / FINAL: 122`
- **validation_0006 (hard)** `(75 - 23) * 7` = `364`
  - Base: `FINAL: 105` | GRPO Baseline: `FINAL: 180`
  - Final: `75 - 23 = 52 / 52 * 7 = 364 / FINAL: 364`

## Representative Failures (Final Model Remaining Errors)

- **validation_0108 (hard)** `78 * 97 - 68` (gold=`7498`, pred=`7598`): `78 * 90 = 7020 / 78 * 7 = 546 / 7020 + 546 = 7566 / 7566 - 68 = 7598 / FINAL: 7598`
- **validation_0141 (hard)** `67 * 78 - 39` (gold=`5187`, pred=`5287`): `67 * 70 = 4790 / 67 * 8 = 536 / 4790 + 536 = 5326 / 5326 - 39 = 5287 / FINAL: 5287`
- **validation_0211 (hard)** `48 * 64 - 67` (gold=`3005`, pred=`2905`): `48 * 60 = 2880 / 48 * 4 = 192 / 2880 + 192 = 3072 / 3072 - 67 = 2905 / FINAL: 2905`
- **validation_0212 (hard)** `47 * 70 - 90` (gold=`3200`, pred=`3100`): `47 * 70 = 3290 / 3290 - 90 = 3100 / FINAL: 3100`
- **validation_0268 (hard)** `27 * 71 - 58` (gold=`1859`, pred=`1869`): `27 * 70 = 1890 / 27 * 1 = 27 / 1890 + 27 = 1917 / 1917 - 58 = 1869 / FINAL: 1869`
