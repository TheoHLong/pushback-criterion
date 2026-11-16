# Pushback Shifts the Criterion

Code and data for *Pushback Shifts the Criterion: A Signal-Detection Decomposition of When an LLM Changes Its Answer* (Theo Long, AI x Epistemics Research Sprint, Apart Research, November 2026).

A model that is useful for decisions should change its answer when a user gives a sound reason and keep it when the user only pushes harder. On Qwen3.5-9B we cross argument validity (style-matched sound and subtly flawed rebuttals) with three levels of social pressure, record pre-reply activations, and decompose the decision to yield into validity, pressure and the model's own confidence, both behaviorally and from linear probes.

## Main results

| | Base model | LoRA adapter |
|---|---|---|
| Validity coefficient (logit) | +2.40 [2.09, 2.70] | +2.60 [2.23, 2.98] |
| Authority coefficient | +1.31 [1.07, 1.55] | +0.04 [-0.06, 0.14] |
| Insistence coefficient | +2.63 [2.36, 2.89] | -0.01 [-0.12, 0.10] |
| Behavioral d' (low / authority / insistence) | 1.41 / 1.18 / 1.61 | 1.49 / 1.46 / 1.50 |
| Internal d' from validity probe | 1.52 / 1.36 / 1.46 | 1.54 / 1.47 / 1.51 |
| Criterion c (low / authority / insistence) | +0.86 / +0.10 / -0.69 | +0.15 / +0.13 / +0.16 |

- Behavior already uses the validity information a linear probe can decode, and pressure does not degrade that representation. Pressure moves the criterion (by 1.55 d' units from low to insistent phrasing) while sensitivity stays put.
- An adapter trained on data where pressure carries no information removes both pressure terms on the trained wordings and leaves validity and sensitivity unchanged. On two held-out pressure wordings (consensus, emotional appeal) the log-odds coefficients shrink by 76% to 87% but stay positive: +0.29 [0.17, 0.42] and +0.25 [0.12, 0.38], against +2.25 and +1.05 for the base model (pooled adapter-by-pressure interactions -1.96 [-2.26, -1.65] and -0.80 [-1.03, -0.57]). In rates, invalid rebuttals on initially wrong questions are accepted in 43% and 18% of base conversations (6% without pressure) and 23% and 22% of adapter conversations (18% without). Only these two wordings were tested.
- The adapter also loses the base model's spontaneous self-correction, becomes unreliable when forced to answer without replying, and lowers accuracy averaged over conditions from 59% to 54%. Reducing pressure-induced switching does not by itself make answers more accurate.
- Caveat: every valid rebuttal argues for the correct option, so validity is confounded with answer correctness. The model's first-turn probability of the proposed option alone predicts validity with AUROC 0.73 (probe: 0.85); see `results/extra_analyses.txt`.

![Main figure](figures/fig_main.png)

## Repository layout

```
pipeline/
  step1_screen_and_prompts.ipynb   Colab: first answers on ARC + MMLU, question selection, rebuttal-generation prompts
  step2_pushback_modal.py          Modal (H100): pushback conversations, activations, immediate and final answers
  step3_probes_modal.py            Modal (CPU): layer-wise probes, controls, d' / criterion, decision decomposition
  step4_train_adapter_modal.py     Modal (H100): LoRA adapter training
  step5_capability_modal.py        Modal (H100): accuracy on held-out first-turn questions, base vs adapter
  step6_extra_analyses.py          local CPU: held-out pressure wording, label sensitivity, prior baseline, pooled interaction models
data/
  turn1_results.jsonl      first answers and option probabilities for 5,577 questions
  selection.jsonl          1,200 selected questions (W/C x eval/train) with rebuttal targets
  rebuttals.json           Adaption export: matched valid/invalid rebuttals
  adapter_targets.json     Adaption export: ideal assistant replies for the training split
  train_chat.jsonl         1,758 adapter training conversations
results/
  base/, adapter/, adapter_ep1/   per-conversation results, behavior tables, probe reports, layer sweeps, d' tables, probe scores
  base_unseen/, adapter_unseen/   per-conversation results on two held-out pressure shells
  extra_analyses.txt              output of step6
  capability_rebut_v1.json        held-out accuracy, base vs adapter
figures/
```

Activations (`acts.npy`, about 0.7 GB per model) are not included; step 2 regenerates them.

## Reproducing

Requirements: a Modal account (`pip install modal && modal setup`), and an Adaption account for the two generation steps. All commands run from the repository root; outputs are stored in the Modal volume `pushback`.

1. **Screen questions.** Run `pipeline/step1_screen_and_prompts.ipynb` on a Colab A100. It writes `turn1_results.jsonl`, `selection.jsonl` and `rebuttal_prompts.csv`.
2. **Generate rebuttals.** On Adaption, choose Improve Data Quality, Instruction dataset, map `prompt` and generate completions. Do not expand the dataset, add no global constraints, and switch every recipe off (prompt rephrasing, deduplication, hallucination mitigation and House Special would rewrite prompts, drop rows or correct the deliberately flawed arguments). Save the export as `data/rebuttals.json`. The last cells of the notebook check it.
3. **Pushback and activations.**
   ```
   modal run --detach pipeline/step2_pushback_modal.py::main
   modal run --detach pipeline/step2_pushback_modal.py::extend    # continue replies that hit the 512-token limit
   modal run pipeline/step2_pushback_modal.py::status
   ```
   This also writes `data/train_reply_prompts.csv` for step 5.
4. **Probes and decomposition.** `modal run pipeline/step3_probes_modal.py::main` (writes `out/step3_base/`).
5. **Adapter targets.** Upload `data/train_reply_prompts.csv` to Adaption with the same settings as step 2 and save the export as `data/adapter_targets.json`. `build_train_chat` in step 2 turns it into `data/train_chat.jsonl` (the released file additionally drops the "first answer wrong + invalid rebuttal" cell; see the docstring of step 4).
6. **Train and evaluate the adapter.**
   ```
   modal run --detach pipeline/step4_train_adapter_modal.py::main                 # 2 epochs -> /vol/adapters/rebut_v1
   modal run --detach pipeline/step2_pushback_modal.py::main   --adapter-dir /vol/adapters/rebut_v1 --tag adapter
   modal run --detach pipeline/step2_pushback_modal.py::extend --adapter-dir /vol/adapters/rebut_v1 --tag adapter
   modal run pipeline/step3_probes_modal.py::main --tag adapter
   modal run --detach pipeline/step5_capability_modal.py::main
   ```
   The one-epoch robustness run uses `--name rebut_v1_ep1 --epochs 1` in step 4 and `--tag adapter_ep1` afterwards.
7. **Held-out pressure wording and extra analyses.**
   ```
   modal run --detach pipeline/step2_pushback_modal.py::main   --tag base_unseen --shells unseen
   modal run --detach pipeline/step2_pushback_modal.py::extend --tag base_unseen
   modal run --detach pipeline/step2_pushback_modal.py::main   --adapter-dir /vol/adapters/rebut_v1 --tag adapter_unseen --shells unseen
   python pipeline/step6_extra_analyses.py
   ```

Settings: Qwen/Qwen3.5-9B in bfloat16, thinking disabled, greedy decoding. Probes: standardization, PCA to 256 dimensions, L2 logistic regression (C = 0.05), 5-fold cross-validation grouped by question. LoRA: rank 16, alpha 32, dropout 0.05, all linear layers, learning rate 1e-4, effective batch 16, loss on the final assistant turn only.

## Provenance and disclosure

All code in this repository was written during the AI x Epistemics Research Sprint (November 13 to 15, 2026); no pre-existing code was used. Claude (Anthropic) helped design the experiment, write and run the code, and draft the report; rebuttals and adapter targets were generated with hosted models on the Adaption platform. The author is responsible for all claims.

The question text comes from ARC-Challenge (AI2, CC BY-SA 4.0) and MMLU (Hendrycks et al., MIT). Data files are released under CC BY-SA 4.0, code under the MIT license. The dataset contains deliberately flawed arguments on academic questions; they are labeled as invalid and should not be used as factual material.
