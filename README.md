# qwen-grpo-arithmetic

LoRA fine-tuning of Qwen2.5-0.5B-Instruct for arithmetic reasoning, with SFT and GRPO, under
1M trainable parameters.

NYU Tandon Deep Learning, Fall 2026, Project 2, Kaggle competition `nyu-dl-f26-project-2`.
The base model stays frozen. The final adapter (`exp_sft1_twostep_grpo`) has 946,176 trainable
LoRA parameters, reaches 98.33% on the 300 row validation set and 0.96666 on the public
leaderboard.

By Harsh Kumar Sah (hs6259).

## Results

| Run | Stage | LoRA | Params | Val all | Easy | Medium | Hard | Kaggle public |
|---|---|---|---|---|---|---|---|---|
| `exp_sft1_twostep_grpo` (final) | two_step SFT 1 ep + GRPO 100 steps | qkvo7 | 946,176 | **98.33%** | 100% | 100% | 95% | 0.96666 |
| `exp_sft1_qkvo7_twostep` | two_step SFT 1 ep | qkvo7 | 946,176 | 98.00% | 100% | 100% | 94% | |
| `exp_grpo3_hardfocus` | GRPO 150 steps from final adapter, hard_focus | qkvo7 | 946,176 | 98.00% | 100% | 100% | 94% | |
| `exp_sft_qkvo7_full` | full SFT 3 ep | qkvo7 | 946,176 | 97.67% | 99% | 100% | 94% | |
| `exp_sft1_grpo` | full SFT 1 ep + GRPO 100 steps | qkvo7 | 946,176 | 97.67% | 100% | 99% | 94% | |
| `exp_sft2_decomp_grpo` | decomposed SFT + GRPO 100 steps | qkvo7 | 946,176 | 97.00% | 97% | 99% | 95% | |
| `exp_sft1_qvmlp2_full` | full SFT 1 ep | qvmlp2 | 964,608 | 97.00% | 100% | 100% | 91% | |
| `exp_sft1_qkvo7_full` | full SFT 1 ep | qkvo7 | 946,176 | 96.67% | 100% | 99% | 91% | |
| `exp_sft1_qvmlp2_grpo` | full SFT 1 ep + GRPO 120 steps | qvmlp2 | 964,608 | 96.67% | 99% | 100% | 91% | |
| `exp_sft3_grpo_shaped` | full SFT 3 ep + GRPO 120 steps, low KL | qkvo7 | 946,176 | 96.67% | 99% | 99% | 92% | |
| `run` (starter GRPO) | GRPO 150 steps | qv8 | 540,672 | 48.00% | 97% | 44% | 3% | |
| base model | none | | 0 | 46.67% | 95% | 42% | 3% | |

Validation has 100 rows per difficulty. Every run used seed 42 on an Apple M5 Pro (MPS),
except `exp_grpo3_hardfocus`, which ran on an NVIDIA A100 40GB on the NYU HPC cluster. The
final model gets 5 rows wrong, all hard `a * b - c` problems with 2 digit numbers, mostly a
slip in the last subtraction. `exp_sft2_decomp_grpo` tried to fix them with traces that split
the multiplication by place value and the subtraction into steps. It fixed 2 of the 5 but broke
6 others (including easy subtraction), so it stays a negative result.
`exp_grpo3_hardfocus` ran 150 more GRPO steps from the final adapter and dropped to 98.00% (94%
on hard). Before that run, a scoring pass (8 samples per prompt at temperature 1.0) found only
109 of the 1,800 training prompts where the final model was sometimes right, 94 of them hard, so
GRPO had almost no reward variance left to learn from. Training time and peak
memory per run are in `experiments/exp_*/stats.json`, per step logs in `experiments/exp_*/history.json`.

`plots/` holds the accuracy comparison, the GRPO reward curves and `summary.md` with sample
successes and failures.

## Quick start

Python 3.11, PyTorch 2.x. Uses CUDA if there is one, then Apple MPS.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python reward.py
```

The course data is not in the repo. Unzip `project2_data.zip` into `data/`:

```
data/train.csv              1,800 labeled rows, the only training data
data/validation.csv         300 labeled rows with a difficulty column, for selection only
data/test.csv               600 unlabeled rows
data/sample_submission.csv  format only, -999999 marks an invalid answer
```

The base model `Qwen/Qwen2.5-0.5B-Instruct` downloads from Hugging Face on first use.

## How it works

The prompt and answer parser come from the starter `reward.py`: the model has to end with
`FINAL: <integer>`, and decoding is greedy with at most 128 new tokens.

1. **SFT warm start.** `train.csv` rows are turned into short worked traces. `two_step` traces
   do one operation per line, for example
   `66 * 70 = 4620 / 66 * 8 = 528 / 4620 + 528 = 5148 / 5148 - 26 = 5122 / FINAL: 5122`.
   `full` traces are longer. Two step traces were both more accurate and about half as long
   (63 tokens at most).
2. **GRPO.** Starting from the SFT adapter, 100 steps of GRPO with a KL anchor (`beta 0.04`),
   6 generations per prompt at temperature 1.1, lr 1e-5, a shaped reward (correct answer plus
   format) and `hard_focus` sampling that oversamples hard training rows.

GRPO alone stalls: the base model gets almost every hard prompt wrong, so the reward has no
variance within a group. Zero-shot chain of thought scored 0/20.

| LoRA preset | Target modules | Rank | Params |
|---|---|---|---|
| `qkvo7` (final) | q, k, v, o | 7 | 946,176 |
| `qvmlp2` | q, v, gate, up, down | 2 | 964,608 |
| `qv8` (starter) | q, v | 8 | 540,672 |

## Reproduce

Final model:

```bash
python train_pipeline.py sft --preset qkvo7 --trace-mode two_step --epochs 1 --output experiments/exp_sft1_qkvo7_twostep
python train_pipeline.py grpo --init-adapter experiments/exp_sft1_qkvo7_twostep/adapter --preset qkvo7 \
  --steps 100 --lr 1e-5 --beta 0.04 --temp 1.1 --num-generations 6 --max-comp-len 96 \
  --reward shaped --mix hard_focus --output experiments/exp_sft1_twostep_grpo
```

Decomposed trace experiment (starts from the final adapter):

```bash
python train_sft2_decomp.py --init-adapter experiments/exp_sft1_twostep_grpo/adapter --output experiments/exp_sft2_decomp_grpo/sft_stage
python train_pipeline.py grpo --init-adapter experiments/exp_sft2_decomp_grpo/sft_stage/adapter --preset qkvo7 \
  --steps 100 --lr 1e-5 --beta 0.04 --temp 1.1 --num-generations 6 --max-comp-len 128 \
  --reward shaped --mix hard_focus --output experiments/exp_sft2_decomp_grpo
```

The other runs follow from the settings in their `stats.json`. The starter baseline is
`python baseline.py train --steps 150 --output experiments/run`.

## Inference

`infer.py` loads the frozen base model, applies one adapter, checks the LoRA parameter count
(at most 1,000,000) and decodes greedily.

```bash
python infer.py                                   # data/test.csv with the final adapter -> results/submission.csv
python infer.py --data data/validation.csv --adapter experiments/exp_sft1_twostep_grpo/adapter --output results/exp_sft1_twostep_grpo_val.csv
```

It writes the csv (`id,answer`) and a `.jsonl` file next to it with each completion, and prints
accuracy per difficulty when the data has answers. `python generate_plots_and_summary.py`
rebuilds `plots/` from the saved validation outputs.

Adapter weights are not in the repo (see `.gitignore`), so training has to be rerun before
inference on a fresh clone.

## Rules

| Rule | How it is kept |
|---|---|
| at most 1M trainable params | `infer.py` and `train_pipeline.py` count the LoRA params and stop above 1,000,000 |
| base model frozen | only LoRA layers are trained, one adapter per submission |
| at most 128 new tokens | `infer.py` asserts `--max-new-tokens <= 128` |
| only `train.csv` for training | no generated problems, harder types are oversampled from `train.csv` instead |
| validation for selection only | validation rows are never used in training |
| no arithmetic solver for predictions | predictions are parsed only from the model's own text |

## Layout

```
reward.py                       prompt, answer parser and starter reward (from the starter kit)
baseline.py                     starter GRPO baseline, updated to run on MPS
baseline_fall26.ipynb           starter Colab notebook
train_pipeline.py               sft, grpo and predict, LoRA presets, shaped reward
train_sft2_decomp.py            SFT stage of the decomposed trace experiment
train_grpo3_hardfocus.py        GRPO-only hard-focus scoring and training script
infer.py                        greedy inference, writes the Kaggle csv
generate_plots_and_summary.py   plots/ from the validation outputs
data/                           course CSVs (train.csv, validation.csv, test.csv; gitignored)
experiments/
  exp_<name>/                   stats.json, history.json, adapter config (weights stay local)
  run/                          starter GRPO run
results/
  exp_<name>_val.*              validation predictions, completions and metrics per run
  base_validation.*             base model on validation
  grpo_validation.*             starter GRPO on validation
  final_validation.*            final model on validation
  submission.*                  the csv sent to Kaggle, its completions and metrics
plots/                          accuracy_comparison.png, reward_curves.png, summary.md
logs/
  run_train.log                 log of the starter GRPO run
```

## References

- Qwen Team, Qwen2.5 Technical Report, 2024
- Hu et al., LoRA: Low-Rank Adaptation of Large Language Models, ICLR 2022
- Shao et al., DeepSeekMath (GRPO), 2024
- Wei et al., Chain-of-Thought Prompting Elicits Reasoning in Large Language Models, NeurIPS 2022
- Hugging Face Transformers, TRL and PEFT