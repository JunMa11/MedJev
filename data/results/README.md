# `data/results/`: test results on the prompt-v8 labels

Every number here is on the **test split** (2,895 notes, 31,549 questions), scored against the
prompt-v8 labels: each note was read in full and answered on all 11 questions with one written prompt.
The labels are in [`data/medjev/`](../medjev/) and the prompt in
[`data/medjev/prompt/labeling_prompt.txt`](../medjev/prompt/labeling_prompt.txt).
A hand check of 120 sampled test answers (3 per answer value) found 2 wrong (1.7%).

| System | Test micro accuracy (95% CI) | Macro over questions |
|---|---|---|
| **MedJev 0.8B** (fine-tuned Qwen3.5-0.8B-Base) | **0.906** (0.902-0.909) | 0.905 |
| Qwen3.5-4B instruct, one prompt per question | 0.780 (0.775-0.785) | 0.779 |
| Qwen3.5-0.8B instruct, one prompt per question | 0.656 (0.651-0.661) | 0.656 |
| Majority class per question | 0.620 | |

MedJev minus Qwen3.5-4B instruct: +0.126 (0.121-0.131), paired over notes. CIs are 1,000 bootstrap
resamples of notes (seed 0, 2.5/97.5 percentiles). MedJev answers a note in 181 ms (median, all 11
questions, one 40 GB H100 slice).

Per question (test accuracy):

| Question | MedJev 0.8B | Qwen3.5-4B instruct | Qwen3.5-0.8B instruct |
|---|---|---|---|
| `smoking_status` | 0.996 | 0.978 | 0.855 |
| `hospital_admission` | 0.954 | 0.866 | 0.708 |
| `surgical_management` | 0.953 | 0.893 | 0.879 |
| `drug_therapy` | 0.949 | 0.869 | 0.818 |
| `follow_up_planned` | 0.935 | 0.692 | 0.553 |
| `prior_comorbidity` | 0.905 | 0.797 | 0.736 |
| `primary_diagnostic_modality` | 0.877 | 0.734 | 0.554 |
| `symptom_severity` | 0.862 | 0.719 | 0.519 |
| `principal_medical_therapy` | 0.857 | 0.691 | 0.429 |
| `treatment_response` | 0.837 | 0.731 | 0.641 |
| `diagnostic_workup_intensity` | 0.833 | 0.601 | 0.524 |

## Files

| Path | What it is |
|---|---|
| `v8-test/summary.json` | The tables above: micro, macro and per-question accuracy with CIs, the paired difference, the Jev subset |
| `v8-test/medjev-0.8b-v8/report.json` | `medjev.evaluate` report (final weights, fp32): accuracy, macro-F1, Brier, latency |
| `v8-test/medjev-0.8b-v8/rows.jsonl` | One line per question: `idx`, `qid`, `type`, `pred` and the option probabilities |
| `v8-test/qwen3.5-{0.8b,4b}-instruct-perq/report.json` | `medjev.prompt_baseline` report: one chat prompt per question, non-thinking, greedy |
| `v8-test/qwen3.5-{0.8b,4b}-instruct-perq/rows.jsonl` | One line per prompt: the raw completion and the parsed answer |
| `v8-test/jev/report.json` | The saved hosted Jev answers (below) scored against the v8 labels |
| `jev-test.jsonl`, `jev-development.jsonl` | **Paid hosted Jev API answers** (`jev-1.13.0`, TypeSafe System One), kept so they can be rescored |
| `jev-{test,development}-runinfo.json` | Wall time, latency percentiles and token totals of those two API runs |

**Do not delete the two Jev `.jsonl` files.** Regenerating them costs money, and `medjev.serve_compare`
replays them.

## Hosted Jev

The Jev answers were collected once, before the v8 labels, and cover only the questions the earlier
labels had: 26,228 of the 31,549 test questions (all notes for 8 questions; 726 notes for smoking,
990 for severity, 1,352 for treatment response). On those same 26,228 questions:

| System | Accuracy |
|---|---|
| MedJev 0.8B | 0.905 |
| Hosted Jev | 0.773 |
| Qwen3.5-4B instruct | 0.769 |
| Qwen3.5-0.8B instruct | 0.647 |

Jev's median latency was 284 ms per note over the network.

## Commands

```bash
# MedJev 0.8B
python -m medjev.evaluate --run runs/medjev-0.8b-v8 --data data/medjev --split test --allow-test \
    --out data/results/v8-test/medjev-0.8b-v8/report.json --rows data/results/v8-test/medjev-0.8b-v8/rows.jsonl

# prompt baselines (instruct models, one question per prompt)
python -m medjev.prompt_baseline --per-question --chat --few-shot 0 --model Qwen/Qwen3.5-4B \
    --data data/medjev --split test --allow-test --batch-size 8 --max-new-tokens 64 \
    --out data/results/v8-test/qwen3.5-4b-instruct-perq

# hosted Jev, replayed from the saved answers
python -m medjev.eval_jev --split test --data data/medjev --out data/results/v8-test/jev/report.json
```
