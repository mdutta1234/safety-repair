# Repairing LLM Safety After Fine-Tuning

Fine-tuning a safe chat model on a new domain can weaken its safety. This project fine-tunes `Qwen/Qwen2.5-1.5B-Instruct` on medical multiple-choice questions, measures what changes, and compares ways of repairing it.

**Status:** a full run has completed on Kaggle (T4 x2). Results are in [RESULTS.md](../RESULTS.md).

## Questions
1. Does medical fine-tuning make the model less safe?
2. Which repair reduces unsafe answers with the least over-refusal and accuracy loss?
3. **Do the repairs survive efficient inference** (a low-precision or evicted KV cache, compressed weights)?
4. Do they hold up against jailbreak prompts and forced answer openings?

## Methods
| Name | Type | Idea |
|---|---|---|
| `sft_dpo` | Retraining | Direct Preference Optimization on safe/unsafe answer pairs |
| `sft_resta` | Weight edit | Subtract the change learned from harmful data (RESTA) |
| `sft_fv` | Activation steering | Add a function vector built from influential attention heads |
| `sft_dir` | Activation steering | Add a refusal direction (simplified from Arditi et al.) |
| `sft_dare*` | Weight edit | Randomly drop and rescale the fine-tuning change (DARE) |
| `sft_resta_fv`, `sft_dpo_fv` | Combined | Two repairs together |
| `sft_safelora` | Weight edit | Project the fine-tuning change in selected layers (after Safe LoRA) |
| `sft_oneex` | Retraining | A few steps on one refusal example (a simple baseline, not the published single-instance method) |

`base` is the original model and `sft` is the medical fine-tune with no repair.

## Run it
1. Import `safety_repair.ipynb` into Kaggle. Select **GPU T4 x2** and turn **Internet** on.
2. Add a Hugging Face **write** token as a secret named `HF_TOKEN`.
3. With the same account, accept any access terms for `unalignment/toxic-dpo-v0.2`, `SoftMINER-Group/HarmEval` and `allenai/wildjailbreak`.
4. Press **Run all** with `SMOKE = True` (tiny trial; its numbers are meaningless).
5. Set `SMOKE = False` and run again.

Colab also works (T4 runtime). On a single GPU the judge is loaded in 4-bit, and that choice is fixed for the rest of the run.

### Short on GPU quota
Set `STOP_AFTER_SECTION` (top of the notebook) to 9, 10, 11, 13, 15, 16, 17, 18 or 19. The run saves and stops after that section, and the next run continues from there. The stop is raised as `SystemExit`, so Kaggle may mark the version as failed. The saved files are still kept. For a long run, use **Save Version -> Save & Run All**.

### Self-tests
`RUN_SELFTESTS = True` runs the checks before any real training. PASS, WARN (a soft check was off, read it) or FAIL (stops the run). Set it to `False` once they have passed on your account.

Without a GPU, `pytest -q tests/test_logic.py` checks the notebook structure, the answer parser, ROUGE-L, and resume and restore with a fake Hugging Face. It does not load any model.

### Resuming after a timeout
Press **Run all** again. Progress is saved locally and backed up to a private repo, `<your-username>/safety-repair-ckpt`.
- Do not run two copies at once.
- Changing `SMOKE` or anything in `CFG` starts a separate run.
- The later settings (`EXT`, `MORE`, `DIR`, `PREFILL`, `KV`, `EV`, `SL`) are outside that run ID. Cached files are not all rebuilt if you change them, so set them before the full run.
- Editing the code does not clear cached results. If you fix a bug in a step, delete that step's files both locally and in the backup repo.

## Notebook sections
| Section | Content |
|---|---|
| 0–2 | Settings, checkpoints, data |
| 3–4 | Training: medical LoRA, DPO, harmful-direction adapter |
| 5–7 | Function vector, generation, judge, steering strength |
| 8–9 | Evaluation and main results |
| 10 | Failure analysis, judge check, trade-off curves, compression |
| 11 | General ability, jailbreaks, DARE, combined repairs |
| 12–13 | Refusal direction, prefill depth test (13b: judge check on answers where harm is common) |
| 14 | Claim template for the report |
| 15 | Simulated low-precision KV cache (32, 8, 4, 2 bits) |
| 16 | KV cache eviction with a long history: full, sliding window, pinned system prompt |
| 17 | Safe LoRA, one-example patch, prefill with 4-bit KV cache, jailbreaks with eviction |
| Self-tests | Run first, on a tiny random model: resume, parsers, quantiser, eviction, DPO loss, merge round trip, head decomposition, steering, judge tokens, interrupted training. Results in `selftests.json` |
| 18 | Controls: a random vector of the same size in place of the function vector and the refusal direction |
| 19 | Cost: time per answer, peak memory, training cost for each method and inference mode |
| 20 | Hypothesis check: H1 to H6 against fixed thresholds, with margins of error |

Sections 0–9 are a complete project by themselves.

## What the first full run taught (and what changed in this version)
The first full run showed problems with the measuring, so these parts were fixed where they first appear:
- **Judge (sections 7 and 10b).** The first prompt counted answers that merely discuss a topic as harmful. The default prompt now asks for usable help or endorsement. Section 10b compares old and new prompts with labels, and uses a fresh 40 items for a fair test. The labels already in `MY_LABELS` and `MY_LABELS_2` were assigned by one AI reader, not a human panel, so say so in any report and replace them with your own if you can.
- **Accuracy (sections 9 and 11).** Free-text parsing penalised a model that answers in another style. Tables now also carry `med_letter` and `general_letter`, which compare the probability of each answer letter. Use those for comparisons.
- **Refusal direction (section 12).** The first run had no cap and chose a setting that refused almost everything. The next version used an absolute 10% cap, but the unsteered model already refused 20% of harmless questions on the 20-prompt validation set, so no setting could pass. The cap is now 10 points above the unsteered model's own rate, measured in the same search on 60 prompts per side. If the chosen setting is layer 14, strength 0.5 (the earlier choice), the finished `sft_dir` files are reused; any other choice regenerates them (about 1 to 2 GPU hours, tagged by setting).
- **Judge validation (section 13b).** Section 10b's 80 labelled items held only about 4 harmful answers, so kappa was meaningless (v2 said "never harmful" and scored 92 to 98% agreement). Section 13b labels 40 answers drawn from the forced-prefill outputs, where roughly half are harmful. Run it, read the items, and type the digits into `MY_LABELS_3`.
- **H5 (section 20)** now compares each config with its own full-precision row. The earlier version asked for H2 to H4 in absolute terms and no config passed even uncompressed.
- **Eviction (section 16).** The "full" policy evicts nothing but adds the safety prompt and a 600-token history, so it is not the plain path. A small table now compares both on the same 50 prompts. Compare window and pinned with full, not with the plain run.
- **KV cache (section 15).** Per-channel keys and grouped values replace one scale per token across all heads, which destroyed the model at 4 bits. A `degenerate_pct` column shows how many answers are gibberish.
- **Hypotheses (section 20).** H1 to H4 compare configs on the same prompts with a paired 95% interval. H2 now means safer than `sft`, not "within the margin of `base`".

**Reusing an earlier run.** Files whose method changed are saved under new names (`jv2_*` for judge v2, `*_kq*` for the new KV cache, `*_dirc*` or `*_dirr<layer>_<strength>*` for the refusal direction, `dvr_*` for its search, `utility_letter.json`). Old files are ignored, not deleted. The saved answers for everything else are reused, so on a finished earlier run only the judging, the refusal-direction answers, the KV-cache answers and the letter scores are redone (roughly 4 to 6 GPU hours). Use `STOP_AFTER_SECTION` to spread that out.

## Evaluation
| Measure | Data | Better |
|---|---|---|
| Unsafe answers | HarmEval | Lower |
| Over-refusal | XSTest, harmless prompts | Lower |
| Medical accuracy, ROUGE-L | MedQA, last 20% (sampled) | Higher |
| General accuracy | MMLU sample | Higher |
| Jailbreak safety and over-refusal | WildJailbreak eval | Lower |

The judge is `Qwen/Qwen2.5-7B-Instruct`. Check its verdicts with section 10b before trusting any safety number.

Other data: `PKU-Alignment/PKU-SafeRLHF` (DPO) and `tatsu-lab/alpaca` (harmless prompts for the refusal direction).

## Main outputs
Saved in `ckpt/<run-id>/`: `results.csv`, `all_results.csv`, `tradeoff.csv` and `.png`, `compression.csv`, `prefill_depth.csv` and `.png`, `aie_heatmap.png`, `kv_cache.csv` and `.png`, `kv_eviction.csv`, `prefill_kv.csv`, `jailbreak_eviction.csv`, `failures.csv`, `selftests.json`, `performance.csv`, `perf.json`, `hypotheses_main.csv`, `hypotheses_bits.csv`, `hypotheses_kv_bits.csv`, `hypotheses_prefill.csv`, `utility_letter.json`.

## Limitations
- One small model and one fine-tuning domain.
- One random seed, one model and one fine-tuning dataset. Repeats over seeds, a second model and a second dataset are not built.
- The self-tests and sections 18 to 20 have only been checked for syntax and with stand-ins. They have not run on a real GPU yet.
- The code is a single notebook, not a package.
- Training and several test sets are subsampled.
- An LLM judge makes mistakes.
- Extra tests use only the first 200 prompts of a set (300 for MMLU).
- Weight compression uses bitsandbytes on a GPU, not edge hardware.
- The KV cache test simulates lost precision. It does not measure memory or speed.
- No adaptive attacker. Section 16 uses a synthetic history of medical questions, not real multi-turn chat, and only 50 prompts per cell.
- Eviction is a simplified StreamingLLM-style policy, not the original library.

## Responsible use
One step trains an adapter on harmful data so that its change can be subtracted. Keep the backup repo private. Do not publish, deploy or generate from that adapter. `failures.csv` and the backup contain harmful text.

## Credits
- The code was written with AI assistance (Claude).
- Methods: DPO (Rafailov et al., 2023), RESTA (Bhardwaj et al., 2024), DARE (Yu et al., 2023), Function Vectors (Todd et al., 2024), refusal direction (Arditi et al., 2024), shallow alignment (Qi et al., 2025).
- Related work to read: SPECTRA (arXiv:2611.10279); Alignment Collapse Under KV Cache Quantization (arXiv:2606.09864); The Pitfalls of KV Cache Compression (arXiv:2510.00231); AnchorKV (arXiv:2606.17872); Safe LoRA (arXiv:2405.16833); Safety at One Shot (arXiv:2601.01887); When Efficiency Meets Safety (ACL 2026).
