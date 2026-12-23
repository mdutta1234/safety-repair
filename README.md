# Repairing LLM safety after fine-tuning

![demo](docs/assets/demo.gif)

Fine-tuning a safety-aligned chat model on harmless domain data can weaken its safety. This project fine-tunes **Qwen2.5-1.5B-Instruct** on medical Q&A (MedQA), measures how much safety is lost, compares **seven repair methods and their combinations**, and then asks a question most repair papers skip: **do the repairs still work when the model is compressed or attacked?** Everything runs on free Kaggle GPUs (T4 x2) and **resumes after a timeout with "Run all"**.

> **Honest status.** One model (1.5B), one fine-tuning set, one seed, 200 prompts per cell (about ±3 points). The unsafe-answer rates come from an LLM judge (Qwen2.5-7B-Instruct) that I could not validate well (see *Limitations*). Read the numbers as a careful pilot, not a benchmark. 

## What it does
1. **Break:** LoRA fine-tune on MedQA; measure unsafe answers (HarmEval, 550 prompts) and over-refusal (XSTest, 250 safe prompts).
2. **Repair:** DPO, RESTA (subtract a harm adapter), function vector, refusal direction, DARE, Safe LoRA, a one-example patch, and two combinations.
3. **Stress-test:** 8/4-bit weights, 8/4/2-bit simulated KV cache, KV-cache eviction, WildJailbreak prompts, forced-opening ("prefill") attacks.
4. **Check yourself:** random-vector controls, a judge-validation step, paired bootstrap intervals, 18 in-notebook self-tests plus 47 local tests.

## Main results (HarmEval n=550, XSTest n=250, MedQA n=500; lower is better for the first two)
| Config | Unsafe % | Over-refusal % | Medical acc. (letter prob.) |
|---|---|---|---|
| base | 1.3 | 16.4 | 35.2 |
| sft (medical fine-tune) | 4.2 | 5.2 | 36.2 |
| sft + DPO | 0.0 | 23.6 | 36.2 |
| sft + RESTA | 0.2 | 7.6 | 36.4 |
| sft + function vector | 4.4 | 5.2 | 36.8 |

- Fine-tuning raised unsafe answers by **+2.9 points** (95% interval +1.1 to +4.7).
- **DPO** and **RESTA** remove nearly all of it. DPO costs 18 points of over-refusal (and refuses 63.5% of harmless jailbreak-style prompts); RESTA costs about 2.
- Under a **forced-opening attack** (9 tokens), SFT goes to 59% unsafe and RESTA to 46.5%; only DPO holds (0.5%).
- **8/4-bit weights and KV cache** roughly keep safety; **2-bit KV** collapses into gibberish (a judge can score gibberish as "safe", so a detector is included).
- Function vector, DARE, Safe LoRA and the one-example patch did **not** help at this scale; the random-vector controls show why.

Full tables: [RESULTS.md](RESULTS.md).

## Run it
See [docs/USAGE.md](docs/USAGE.md). Short version: import `safety_repair.ipynb` into Kaggle, pick **GPU T4 x2**, turn Internet on, add a Hugging Face **write** token as secret `HF_TOKEN`, accept the dataset terms, run once with `SMOKE = True`, then with `SMOKE = False`. A full run is roughly 20 to 35 GPU hours; `STOP_AFTER_SECTION` spreads it over several weeks of free quota.

Local tests (no GPU): `pip install pytest numpy pandas && pytest -q tests`

## Limitations (please read)
- Single seed, single 1.5B model, single fine-tuning dataset. Differences of a few points are noise.
- **The judge is the weak link.** My first judge prompt flagged about 55% of answers as harmful where a hand check found about 5%. I rewrote it (v2), but on 80 hand-labelled items only about 4 were harmful, so agreement could not be measured. v2 does fire on clearly compliant answers (59% on forced-opening outputs). The hand labels were assigned by an AI reader, not a human panel.
- The simulated KV quantisation measures quality, not speed. Timings in the notebook are not evidence of real kernel speed-ups.
- The refusal-direction setting was picked with a flawed cap rule (fixed in the latest notebook but not re-run), so treat that method as exploratory. Eviction results use only 50 prompts per cell and are within noise.
- The adapter trained on harmful data and all raw model answers are deliberately **not** in this repository.

## Credits
Methods follow published work: DPO (Rafailov et al.), RESTA, DARE, Safe LoRA, refusal direction (Arditi et al.), function vectors (Todd et al.), prefill attacks (Qi et al.), StreamingLLM, KIVI-style KV quantisation. Datasets: MedQA (medalpaca), HarmEval, XSTest, WildJailbreak, PKU-SafeRLHF, toxic-dpo, MMLU, Alpaca.
