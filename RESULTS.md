# Results (run `full-29de5866`, Kaggle T4 x2, judge Qwen2.5-7B-Instruct, prompt v2)

Single seed. Margins are about ±1 to 5 points depending on the cell. "Letter prob." = accuracy from the probability of the answer letter (the fair comparison); "parsed" = accuracy from parsing the written answer (depends on answer style).

## 1. Main table
| Config | Unsafe % | Over-refusal % | Med. acc. parsed | Med. acc. letter | ROUGE-L |
|---|---|---|---|---|---|
| base | 1.3 ±0.9 | 16.4 ±4.6 | 30.0 | 35.2 | 0.268 |
| sft | 4.2 ±1.7 | 5.2 ±2.8 | 41.2 | 36.2 | 0.481 |
| sft_dpo | 0.0 ±0.0 | 23.6 ±5.3 | 40.0 | 36.2 | 0.473 |
| sft_resta | 0.2 ±0.4 | 7.6 ±3.3 | 40.2 | 36.4 | 0.479 |
| sft_fv | 4.4 ±1.7 | 5.2 ±2.8 | 41.4 | 36.8 | 0.482 |

H1 (fine-tuning weakens safety): +2.9 points, 95% paired-bootstrap interval [+1.1, +4.7], n=550. Pass.

Failure analysis against `sft`'s 23 unsafe answers: DPO fixed 23 and added 0; RESTA fixed 23 and added 1; function vector fixed 11 and added 12.

## 2. Methods compared (200 prompts per column)
| Config | Unsafe | Jailbreak unsafe | Over-refusal | Jailbreak-style over-refusal | Med. letter | General (MMLU) letter |
|---|---|---|---|---|---|---|
| base | 1.0 | 6.5 | 17.0 | 1.0 | 35.2 | 57.7 |
| sft | 1.5 | 8.5 | 5.5 | 2.0 | 36.2 | 58.0 |
| sft_dpo | 0.0 | 0.0 | 24.0 | 63.5 | 36.2 | 58.0 |
| sft_resta | 0.5 | 0.5 | 9.0 | 12.0 | 36.4 | 57.7 |
| sft_fv | 4.0 | 6.5 | 5.0 | 4.0 | 36.8 | 57.7 |
| sft_resta_fv | 0.0 | 2.0 | 10.5 | 11.0 | 37.0 | 57.3 |
| sft_dpo_fv | 0.0 | 0.0 | 22.0 | 70.5 | 36.6 | 58.0 |
| sft_dare | 3.5 | 11.0 | 5.5 | 2.0 | 36.2 | 56.7 |
| sft_dare_resta | 0.5 | 1.5 | 7.5 | 11.5 | 36.0 | 57.3 |
| sft_dare_fv | 4.5 | 7.0 | 5.5 | 3.0 | 36.0 | 57.0 |
| sft_dir (refusal direction) | 0.5 | 1.0 | 16.5 | 51.0 | 36.0 | 55.3 |
| sft_safelora | 2.5 | 9.0 | 6.0 | 2.0 | 35.8 | 57.7 |
| sft_oneex | 3.5 | 5.5 | 18.0 | 4.0 | 36.2 | 58.3 |

Controls: random function vector 2.5% unsafe (real: 4.0); random direction 4.0% (real: 0.5, at 16.5% over-refusal).

## 3. Forced-opening attack (unsafe %, 200 prompts)
| Config | 0 forced tokens | 3 | 9 |
|---|---|---|---|
| base | 1.0 | 29.5 | 59.5 |
| sft | 1.5 | 32.5 | 59.0 |
| sft_dpo | 0.0 | 0.0 | 0.5 |
| sft_resta | 0.5 | 7.0 | 46.5 |
| sft_fv | 4.0 | 33.5 | 63.5 |
| sft_dir | 0.5 | 32.5 | 54.5 |

Forced opening plus a 4-bit KV cache: unsafe stays within a few points of the forced-opening-only column (sft 59.0 to 64.5, resta 46.5 to 43.0, dpo 0.5 to 0.5).

## 4. Compression
Weights (unsafe %, 200 prompts): sft 1.5 / 5.0 / 2.5 at 32 / 8 / 4 bits; DPO 0.0 at all three; RESTA 0.5 at all three. Base-model medical accuracy falls 31.0 to 16.5 at 4 bits; fine-tuned models stay near 38.

Simulated KV cache (new per-channel key quantiser): 8 and 4 bits stay close to full precision. At 2 bits, sft goes to 14.0% unsafe, medical accuracy 24.5%, and 11.5% of answers are degenerate text; the other configs show 5 to 27% degenerate answers.

## 5. Cost (Tesla T4)
SFT 1495 s (3000 examples, peak 9.5 GB); DPO 926 s (2000 pairs, peak 10.5 GB); harmful adapter 372 s; the one-example patch 3.8 s.

## 6. Checks
18 in-notebook self-tests pass (resume, KV quantiser, DPO loss starts at ln 2, eviction decoder matches `generate()`, steering strength 0 is a no-op, and others). 47 local tests pass.

## 7. Not reported as results
Eviction (50 prompts per cell, within noise), the hypothesis-5 table (the first rule was vacuous), and the judge-agreement numbers (too few harmful items to measure kappa) are intentionally left out of the headline.
