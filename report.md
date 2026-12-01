---
title: Homework 4 Deputat Anton
author: Deputat Anton
course: Artificial Intelligence · UCU
date: 2026-10-12
---

**Hugging Face Model:** https://huggingface.co/Antondep/mamaylm-gemma-3-4b-uk-math-pal-lora 

Solving grade-5 Ukrainian math word problems with small 4B models is trickier than it looks on the surface. Even when the model understands the Ukrainian text and picks the right formula, doing multi-digit arithmetic, unit conversions, or fraction reduction directly in text tokens often leads to silly calculation slips. Our goal was to push past 99% accuracy on a GPU by pairing a Ukrainian-adapted language model (`INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`) with Program-Aided Language (PAL) execution, where the model writes short Python snippets and lets Python compute the exact answer.

I use the same evaluation setup across every run so the numbers are directly comparable. From `train.csv`, I made a fixed 80/20 stratified split into 1,220 training and 306 validation problems, keeping exact skill ratios. All answers pass through the same canonical normalizer that strips text/units, replaces Ukrainian decimal commas with dots, reduces fractions with `fractions.Fraction`, and formats exact decimals with `decimal.Decimal`. Test predictions are generated on all 3,561 rows of `test.csv`.

Now to the baseline models and prompting strategies before any fine-tuning. I tested two 4B instruction models (`google/gemma-3-4b-it` and `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`) across four prompting variants:

* **Zero-shot:** Direct prompt asking only for `Відповідь: <число>`.
* **CoT:** Step-by-step reasoning in Ukrainian before the final answer line (`max_new_tokens=384`).
* **Few-shot:** 3 examples sampled from the same math skill in `train_split`.
* **Untuned PAL:** Prompting the model to output a ```python``` block assigning `ans = ...`.

| Model | Strategy | Val Accuracy (306) |
| :--- | :--- | :---: |
| `gemma-3-4b-it` | few_shot | 72.55% |
| `MamayLM-Gemma-3-4B-IT-v1.0` | zero_shot | 69.28% |
| `gemma-3-4b-it` | zero_shot | 66.34% |
| `MamayLM-Gemma-3-4B-IT-v1.0` | cot | 57.19% |
| `gemma-3-4b-it` | cot | 55.56% |
| `MamayLM-Gemma-3-4B-IT-v1.0` | few_shot | 25.49% |
| `gemma-3-4b-it` | pal | 12.75% |
| `MamayLM-Gemma-3-4B-IT-v1.0` | pal | 2.29% |

**Results:**
`gemma-3-4b-it` with 3-shot prompting was the strongest untuned run at 72.55%, while `MamayLM` beat Gemma on zero-shot thanks to better Ukrainian comprehension. CoT actually hurt both models because long Ukrainian explanations frequently hit the 384-token limit before reaching the `Відповідь:` line, so our fallback regex grabbed intermediate step numbers. Untuned PAL completely collapsed because untuned 4B models did not follow strict `ans = ...` formatting, and the regex fallback pulled numbers from the prompt examples instead. On validation by skill, even the best 72.55% baseline struggled badly on unit conversions and rounding.

To fix this, I moved to teacher distillation from `Qwen/Qwen3-4B` into `MamayLM-Gemma-3-4B-IT-v1.0` using Unsloth QLoRA. I went through three fine-tuning iterations:

* **SFT v1 (Prose + Code with Answer in Teacher Prompt):** I initially gave `Qwen3-4B` the ground-truth answer to verify its logic and asked for a 2-sentence explanation plus Python code. All 1,220 rows passed, and training loss dropped from 1.48 to 0.10, but validation accuracy was only 52.61%. Three bugs caused this: leaking `Expected Answer` in the teacher prompt made `Qwen3` write shortcuts like `ans = 2` instead of real math expressions; `from fractions import Fraction` failed inside our restricted sandbox `__builtins__`; and right-padding during batched inference corrupted generation.
* **SFT v2 (Blind Code-Only PAL):** I removed the answer from the teacher prompt completely, forced pure ```python``` output, fixed left-padding, and allowed safe imports in the sandbox. `Qwen3-4B` solved 954 / 1,220 training problems cleanly. Fine-tuning `MamayLM` for 4 epochs jumped validation accuracy to 81.05%, with 19 out of 29 skills hitting 100.00%. However, 5 skills stayed stuck at 0.00%-41.67% because `Qwen3-4B` had failed all 266 of those rows during blind distillation, leaving `MamayLM` with zero training examples for `Decimal` and `math.gcd` / `math.lcm`.
* **SFT v3 + Self-Consistency Repair (Final):** I ran a second teacher pass on just the missing 266 rows using the dataset's `hints` column and explicit `Decimal('...')` and `math.gcd` / `math.lcm` instructions. This recovered 222 verified traces, giving 1,176 / 1,220 verified training examples across all 29 skills. At inference time, any problem where greedy execution fails triggers 3-sample stochastic decoding with majority voting over valid executed outputs.

| Run | Verified Train Traces | Val Accuracy (306) | Skills at 100% | Test `"0"` Fallbacks | Public LB |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Best Baseline (`gemma-3-4b-it` few-shot) | — | 72.55% | 7 / 29 | — | — |
| SFT v1 (answer-leaked prose + code) | 1,220 (leaky) | 52.61% | 0 / 29 | — | 0.50749 |
| SFT v2 (blind code-only PAL) | 954 | 81.05% | 19 / 29 | 193 | ~0.81 |
| **SFT v3 + SC Repair (final)** | **1,176** | **99.67%** | **28 / 29** | **0** | **0.993** |

**Skill Breakdown & Error Analysis:**
Adding the 222 decimal and GCD/LCM traces eliminated every single failure in those categories, and self-consistency repair reduced `"0"` execution fallbacks on `test.csv` from 193 down to 0.

| Skill | Topic | Val Count | Best Baseline | SFT v2 | SFT v3 Final |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `D-ADD` | Додавання десяткових дробів | 11 | 90.91% | 0.00% | 100.00% |
| `D-SUB` | Віднімання десяткових дробів | 12 | 75.00% | 0.00% | 100.00% |
| `D-MUL10` | Множення й ділення десяткових на 10, 100, 1000 | 12 | 66.67% | 41.67% | 100.00% |
| `N-GCD` | Найбільший спільний дільник | 10 | 60.00% | 0.00% | 100.00% |
| `N-LCM` | Найменше спільне кратне | 9 | 77.78% | 0.00% | 100.00% |
| `U-MASS` | Одиниці маси: грам, кілограм, центнер, тонна | 11 | 18.18% | 81.82% | 100.00% |
| `U-TIME` | Одиниці часу: секунда, хвилина, година, доба | 10 | 20.00% | 100.00% | 100.00% |
| `N-ROUND` | Округлення натуральних чисел | 12 | 25.00% | 100.00% | 100.00% |
| `WORD-1 / 2` | Текстові задачі в одну та дві дії | 24 | 87.50% | 100.00% | 100.00% |
| `N-DIVREM` | Ділення з остачею | 12 | 75.00% | 91.67% | 91.67% |

Out of all 306 validation problems, SFT v3 missed only 1 single problem (in `N-DIVREM`), caused by slightly ambiguous wording in a remainder word problem rather than a Python syntax or arithmetic error.

**Prerequisites:**
* **Hardware:** NVIDIA Tesla T4 GPU (15 GB VRAM)
* **Runtime:** Google Colab (Ubuntu Linux, CUDA 13.0)
* **Dependencies:** `pip install -q unsloth pandas scikit-learn tqdm trl datasets huggingface_hub`
* **Execution Order:** Run `01_baselines_and_split.ipynb` first to generate the fixed 80/20 split (`seed=42`) and baseline evaluation tables (~45 min on T4), then run `02_distill_and_qlora_pal.ipynb` to run the two-stage `Qwen3-4B` distillation, 4-epoch QLoRA fine-tuning, validation, and test inference (~55 min total on T4).
**AI Declaration:** I used AI assistance to draft the boilerplate Unsloth training, distillation, and sandbox execution code in the notebooks to speed up development. Several bugs introduced by AI-generated code—such as teacher prompt answer leakage, restricted sandbox imports blocking `Fraction`, and right-padding warnings during batched generation—had to be diagnosed and fixed manually across iterations. All experimental analysis and report text were written and verified by me.
