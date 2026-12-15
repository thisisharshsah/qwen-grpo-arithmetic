# Arithmetic with Qwen2.5-0.5B-Instruct: SFT warm start and GRPO hard focus

## Overview

This project trains a LoRA adapter for Qwen/Qwen2.5-0.5B-Instruct (Deep Learning Project 2, Fall 2026) that solves integer arithmetic expressions and ends each answer with a separate line FINAL: followed by the integer. Training has two stages. First, a supervised fine-tuning (SFT) warm start teaches short step by step working traces whose results are checked against the gold answers. Second, GRPO (Group Relative Policy Optimization) continues from the SFT adapter with a hard focus mix: the train.csv rows the SFT adapter gets wrong or only sometimes right, plus easy and medium anchor rows (about 30% of the mix) so simple arithmetic is kept. The final adapter uses LoRA rank 7 on the q, k, v and o attention projections and has 946,176 trainable parameters, under the 1M (1,000,000) parameter cap. Every prediction is a single greedy completion of at most 128 new tokens.

## Team members

- [Name 1] ([NetID 1])
- [Name 2] ([NetID 2])
- [Name 3] ([NetID 3])

## File layout

- `train_pipeline.py`: shared training code. Its `sft` mode trains the SFT warm start adapter on step by step traces built by `make_trace`; it also has `grpo` and `predict` modes, the LoRA presets (the final runs use `qkvo7`), the shaped GRPO reward and the 1,000,000 parameter cap check.
- `train_grpo3_hardfocus.py`: the grpo3 stage. Its `score` mode runs the SFT adapter on train.csv (one greedy completion and 8 samples per row) to find rows it gets wrong or only sometimes right. Its `grpo` mode continues GRPO from the SFT adapter on those rows plus easy and medium anchor rows.
- `reward.py`: the prompt template, the answer parser (exactly one FINAL: line, and it must be the last nonempty line) and the starter reward.
- `infer.py`: the exact inference script for the submission. Greedy decoding, at most 128 new tokens, writes a CSV with id and answer plus a JSONL with every completion, and prints accuracy by difficulty when the data has answers.
- `diag_greedy.py`: a check that runs greedy decoding on validation.csv at more than one token limit (the sbatch file uses 96 and 256) to find completions that run out of tokens.
- `grpo3_score.sbatch`: Slurm job for the scoring step of grpo3.
- `grpo3_train.sbatch`: Slurm job for grpo3 GRPO training.
- `grpo3-val.sbatch`: Slurm job that runs infer.py on validation.csv and writes grpo3_val.csv.
- `grpo3-test.sbatch`: Slurm job that runs infer.py on test.csv and writes grpo3_test.csv.
- `diag_greedy.sbatch`: Slurm job for diag_greedy.py with the SFT adapter.
- `requirements.txt`: Python packages.
- `train.csv`, `validation.csv`, `test.csv`: the competition data. test.csv has no answer column.
- `grpo3_val.csv`, `grpo3_val.jsonl`: grpo3 predictions and full completions on validation.csv.
- `grpo3_test.csv`, `grpo3_test.jsonl`: the Kaggle submission (600 predictions) and its full completions.
- `exp_sft1_twostep_grpo/adapter/`: the SFT warm start adapter that grpo3 starts from.
- `exp_grpo3_hardfocus/`: the grpo3 run. `adapter/` is the final adapter; `train_scores.jsonl` and `train_scores_summary.json` come from the scoring step; `grpo_mix.json` lists the row ids in the training mix; `history.json` holds the logged training metrics; `stats.json` holds the parameter count, GPU, training time and settings; `train.log` and `score.log` are the console logs.
- `logs/`: Slurm output of the score, train, validation and test jobs.

## Setup

The runs used Python 3.11 in a virtual environment on the NYU Burst cluster.

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

requirements.txt:

```
torch>=2.15
transformers>=5.27
trl>=1.19
peft>=0.22
datasets>=5.2
accelerate>=1.16
matplotlib>=3.11
```

Every job sets these variables. HF_HUB_OFFLINE=1 needs Qwen/Qwen2.5-0.5B-Instruct already in the Hugging Face cache, so leave it out on a first run.

```
export HF_HOME=/scratch/hs6259/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=.
source /scratch/hs6259/docsearch-qlora/.venv/bin/activate
```

Slurm resources in every sbatch file (the training job has a 4 hour limit, the others 1 hour):

```
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
```

## Training

### Stage 1: SFT warm start

The SFT adapter is `exp_sft1_twostep_grpo/adapter`. There is no SFT sbatch file or SFT log in this folder, so this command was reconstructed from the defaults of `train_pipeline.py sft`, with seed 42 (the default). The adapter is saved to the `adapter/` folder inside the output folder.

```
python train_pipeline.py sft --output exp_sft1_twostep_grpo --seed 42
```

Options of `train_pipeline.py sft` with their defaults:

```
--data train.csv
--output (required)
--preset qkvo7          (choices: qv8, qv14, qkvo7, qvmlp2, all1)
--trace-mode full       (choices: full, two_step)
--epochs 3.0
--steps -1              (-1 trains for the given epochs)
--batch 8
--grad-accum 2
--lr 3e-4
--seed 42
```

Fixed in the code: LoRA alpha is 2 times the rank, dropout 0.0, 15 warmup steps, cosine schedule, max length 256, loss on the completion only.

### Stage 2: grpo3 hard focus GRPO

Step 1 scores the SFT adapter on train.csv (`sbatch grpo3_score.sbatch`):

```
python -u train_grpo3_hardfocus.py score 2>&1 | tee exp_grpo3_hardfocus/score.log
```

Step 2 trains with GRPO (`sbatch grpo3_train.sbatch`):

```
python -u train_grpo3_hardfocus.py grpo --init-adapter exp_sft1_twostep_grpo/adapter --output exp_grpo3_hardfocus 2>&1 | tee exp_grpo3_hardfocus/train.log
```

Neither command sets the seed, so both use the default seed 42 (stats.json records seed 42). Defaults of the `score` mode:

```
--data train.csv
--adapter exp_sft1_twostep_grpo/adapter
--output exp_grpo3_hardfocus
--k 8
--temp 1.0
--batch 16
--max-comp-len 96
--seed 42
```

Defaults of the `grpo` mode:

```
--data train.csv
--output exp_grpo3_hardfocus
--init-adapter exp_sft1_twostep_grpo/adapter
--anchor-frac 0.3
--steps 150
--batch 4
--grad-accum 4
--num-generations 8
--max-comp-len 96
--lr 1e-5
--beta 0.02
--temp 1.0
--seed 42
```

Fixed in the code: 15 warmup steps, cosine schedule, top_p 1.0, GRPO loss with one iteration per batch, gradient checkpointing, no vLLM. The mix had 159 rows: 111 focus rows (96 hard, 9 medium, 6 easy) and 48 anchor rows (28 medium, 20 easy). The shaped reward gives 1.0 for a correct answer, 0.0 when there is no valid FINAL: line, 0.25 for a wrong answer whose working lines are all correct arithmetic, and 0.1 for any other wrong answer.

## Inference

grpo3_test.csv was made by grpo3-test.sbatch with this command:

```
python infer.py --data test.csv --adapter /home/hs6259/P2/exp_grpo3_hardfocus/adapter --output grpo3_test.csv
```

Each row gets one greedy completion (no sampling) with at most 128 new tokens; infer.py stops if a higher limit is given. The run saved 600 predictions with 0 invalid answers, the longest completion was 71 tokens, and it took 62.0 s.

Validation used grpo3-val.sbatch:

```
python infer.py --data validation.csv --adapter /home/hs6259/P2/exp_grpo3_hardfocus/adapter --output grpo3_val.csv
```

Defaults of infer.py (the default adapter is the SFT one, so the commands above pass the grpo3 adapter):

```
--data test.csv
--adapter exp_sft1_twostep_grpo/adapter
--output submission.csv
--batch 32
--max-new-tokens 128
```

## Results

Validation accuracy of the final adapter (logs/grpo3-val-77183.out, checked again against grpo3_val.jsonl):

| Split | Accuracy | Correct |
|:-|:-|:-|
| Overall | 98.00% | 294 / 300 |
| Easy | 100.00% | 100 / 100 |
| Medium | 100.00% | 100 / 100 |
| Hard | 94.00% | 94 / 100 |

There were 0 invalid answers and the longest completion was 63 tokens.

Kaggle public score: 0.97777.

## LoRA config and trainable parameters

| Setting | Value |
|:-|:-|
| Base model | Qwen/Qwen2.5-0.5B-Instruct |
| Rank (r) | 7 |
| Alpha | 14 |
| Dropout | 0.0 |
| Target modules | q_proj, k_proj, v_proj, o_proj |
| Bias | none |
| PEFT version | 0.22.0 |
| Trainable parameters | 946,176 (cap 1,000,000) |

The SFT adapter and the final grpo3 adapter have the same LoRA config. GRPO keeps training the same adapter, so the count stays at 946,176.

## GPU and training time

- GPU: NVIDIA A100-SXM4-40GB (Slurm partition c12m85-a100-1).
- grpo3 GRPO training: 656.8 s (about 11 minutes) for 150 steps, peak GPU memory 1.02 GiB.
- SFT training time: the SFT run time was not logged.
- Training reward (shaped reward, logged every 5 steps in history.json): 0.775 at step 5 and 0.786 at step 150, mean 0.889 over the 30 logged points and 0.908 over the last 5.

## Final adapter checkpoint

The final adapter is `exp_grpo3_hardfocus/adapter/` (on Burst: /home/hs6259/P2/exp_grpo3_hardfocus/adapter). It holds adapter_model.safetensors (3.8 MB), adapter_config.json and the tokenizer files. Load it on top of the base model with `PeftModel.from_pretrained`, as infer.py does.

## Citations

- Qwen Team. Qwen2.5 Technical Report. arXiv:2412.15115, 2024.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., and Chen, W. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022. arXiv:2106.09685.
- Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y. K., Wu, Y., and Guo, D. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. arXiv:2402.03300, 2024. This paper introduces GRPO.
- Mangrulkar, S., Gugger, S., Debut, L., Belkada, Y., Paul, S., and Bossan, B. PEFT: State-of-the-art Parameter-Efficient Fine-Tuning methods. https://github.com/huggingface/peft, 2022.
- von Werra, L., Belkada, Y., Tunstall, L., Beeching, E., Thrush, T., Lambert, N., Huang, S., Rasul, K., and Gallouedec, Q. TRL: Transformer Reinforcement Learning. https://github.com/huggingface/trl, 2020.

Coding LLMs were used for help with writing and debugging the code and this README.