"""GRPO-only hard-focus run (exp_grpo3_hardfocus) for Project 2.

Step 1 (score): run the starting adapter on train.csv, greedy plus K samples per row,
to find rows it gets wrong or gets right only sometimes.
Step 2 (grpo): continue GRPO from that adapter on those rows plus ~30% easy/medium
anchor rows, so rollout groups have reward variance and simple arithmetic is kept.
Uses only train.csv (no generated problems, no SFT, no repeated SFT rows).
Only row ids and counts are saved, never expressions or answers.
"""

import argparse
import csv
import inspect
import json
import random
import time
from collections import Counter
from pathlib import Path

from reward import messages, parse_answer
from train_pipeline import (
    PARAM_CAP,
    _peak_stats,
    _save_single_adapter,
    load_base,
    shaped_reward,
)


def load_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def run_score(a):
    import torch
    from peft import PeftModel
    from transformers import set_seed

    set_seed(a.seed)
    model, tok, _, device = load_base(padding_side="left")
    model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval()
    model.config.use_cache = True
    rows = load_rows(a.data)
    out = []
    start = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(rows), a.batch):
            batch = rows[i : i + a.batch]
            prompts = [
                tok.apply_chat_template(
                    messages(r["expression"]), tokenize=False, add_generation_prompt=True
                )
                for r in batch
            ]
            inputs = tok(
                prompts, padding=True, add_special_tokens=False, return_tensors="pt"
            ).to(device)
            plen = inputs["input_ids"].shape[1]
            g = model.generate(
                **inputs,
                max_new_tokens=a.max_comp_len,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            greedy = tok.batch_decode(g[:, plen:], skip_special_tokens=True)
            s = model.generate(
                **inputs,
                max_new_tokens=a.max_comp_len,
                do_sample=True,
                temperature=a.temp,
                top_p=1.0,
                top_k=0,
                repetition_penalty=1.0,
                num_return_sequences=a.k,
                pad_token_id=tok.pad_token_id,
            )
            samples = tok.batch_decode(s[:, plen:], skip_special_tokens=True)
            for j, r in enumerate(batch):
                gold = int(r["answer"])
                preds = [parse_answer(t) for t in samples[j * a.k : (j + 1) * a.k]]
                out.append(
                    {
                        "id": r["id"],
                        "difficulty": r["difficulty"],
                        "greedy_correct": parse_answer(greedy[j]) == gold,
                        "n_correct": sum(p == gold for p in preds),
                        "k": a.k,
                    }
                )
            done = min(i + a.batch, len(rows))
            print(f"scored {done}/{len(rows)} ({time.monotonic() - start:.0f}s)", flush=True)

    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "train_scores.jsonl").write_text("".join(json.dumps(o) + "\n" for o in out))
    summary = {}
    for level in ("easy", "medium", "hard"):
        sub = [o for o in out if o["difficulty"] == level]
        summary[level] = {
            "n": len(sub),
            "greedy_wrong": sum(not o["greedy_correct"] for o in sub),
            "always_right": sum(o["n_correct"] == o["k"] for o in sub),
            "sometimes_right": sum(0 < o["n_correct"] < o["k"] for o in sub),
            "never_right": sum(o["n_correct"] == 0 for o in sub),
        }
    summary["settings"] = {
        "adapter": str(a.adapter),
        "k": a.k,
        "temp": a.temp,
        "max_new_tokens": a.max_comp_len,
        "seed": a.seed,
        "seconds": time.monotonic() - start,
    }
    (a.output / "train_scores_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("END score")


def build_mix(a, rows, rng):
    scores = {}
    for line in (a.output / "train_scores.jsonl").read_text().splitlines():
        o = json.loads(line)
        scores[o["id"]] = o
    focus = [
        r
        for r in rows
        if not scores[r["id"]]["greedy_correct"]
        or 0 < scores[r["id"]]["n_correct"] < scores[r["id"]]["k"]
    ]
    focus_ids = {r["id"] for r in focus}
    n_anchor = round(len(focus) * a.anchor_frac / (1 - a.anchor_frac))
    pool = [
        r
        for r in rows
        if r["difficulty"] in ("easy", "medium") and r["id"] not in focus_ids
    ]
    anchors = rng.sample(pool, min(n_anchor, len(pool)))
    mix = focus + anchors
    rng.shuffle(mix)
    info = {
        "focus": len(focus),
        "focus_by_difficulty": dict(Counter(r["difficulty"] for r in focus)),
        "anchors": len(anchors),
        "anchors_by_difficulty": dict(Counter(r["difficulty"] for r in anchors)),
        "total": len(mix),
        "anchor_frac": len(anchors) / max(1, len(mix)),
        "focus_ids": sorted(focus_ids),
        "anchor_ids": sorted(r["id"] for r in anchors),
    }
    (a.output / "grpo_mix.json").write_text(json.dumps(info, indent=2))
    return mix, info


def run_grpo(a):
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer

    set_seed(a.seed)
    rng = random.Random(a.seed)
    model, tok, bf16, device = load_base(padding_side="left")
    model = PeftModel.from_pretrained(model, str(a.init_adapter), is_trainable=True)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"GRPO Trainable parameters: {n:,}")
    assert 0 < n <= PARAM_CAP

    rows = load_rows(a.data)
    mix, info = build_mix(a, rows, rng)
    print(
        f"GRPO mix: {info['total']} rows, focus {info['focus_by_difficulty']}, "
        f"anchors {info['anchors_by_difficulty']}",
        flush=True,
    )
    ds = Dataset.from_list(
        [{"prompt": messages(r["expression"]), "answer": int(r["answer"])} for r in mix]
    )

    sig = inspect.signature(GRPOConfig.__init__).parameters
    cfg_kwargs = dict(
        output_dir=str(a.output),
        max_steps=a.steps,
        per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum,
        num_generations=a.num_generations,
        max_completion_length=a.max_comp_len,
        learning_rate=a.lr,
        warmup_steps=15,
        lr_scheduler_type="cosine",
        temperature=a.temp,
        top_p=1.0,
        top_k=None,
        beta=a.beta,
        loss_type="grpo",
        num_iterations=1,
        fp16=(device == "cuda" and not bf16),
        bf16=bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_pin_memory=(device == "cuda"),
        use_vllm=False,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        seed=a.seed,
    )
    if "max_prompt_length" in sig:
        cfg_kwargs["max_prompt_length"] = 128
    cfg = GRPOConfig(**cfg_kwargs)

    trainer = GRPOTrainer(
        model=model,
        args=cfg,
        processing_class=tok,
        reward_funcs=shaped_reward,
        train_dataset=ds,
    )
    start = time.monotonic()
    trainer.train()
    _save_single_adapter(model, tok, a.output)
    (a.output / "history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    stats = _peak_stats(
        device,
        start,
        n,
        {
            "stage": "grpo",
            "steps": a.steps,
            "lr": a.lr,
            "beta": a.beta,
            "temp": a.temp,
            "num_generations": a.num_generations,
            "batch": a.batch,
            "grad_accum": a.grad_accum,
            "max_comp_len": a.max_comp_len,
            "reward": "shaped",
            "mix": "train_scored_hard_focus",
            "mix_total": info["total"],
            "mix_focus_by_difficulty": info["focus_by_difficulty"],
            "mix_anchors_by_difficulty": info["anchors_by_difficulty"],
            "seed": a.seed,
            "init_adapter": str(a.init_adapter),
            "preset": "qkvo7",
        },
    )
    (a.output / "stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)
    print("END grpo")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)

    s = sub.add_parser("score")
    s.add_argument("--data", type=Path, default=Path("data/train.csv"))
    s.add_argument("--adapter", type=Path, default=Path("experiments/exp_sft1_twostep_grpo/adapter"))
    s.add_argument("--output", type=Path, default=Path("experiments/exp_grpo3_hardfocus"))
    s.add_argument("--k", type=int, default=8)
    s.add_argument("--temp", type=float, default=1.0)
    s.add_argument("--batch", type=int, default=16)
    s.add_argument("--max-comp-len", type=int, default=96)
    s.add_argument("--seed", type=int, default=42)

    g = sub.add_parser("grpo")
    g.add_argument("--data", type=Path, default=Path("data/train.csv"))
    g.add_argument("--output", type=Path, default=Path("experiments/exp_grpo3_hardfocus"))
    g.add_argument("--init-adapter", type=Path, default=Path("experiments/exp_sft1_twostep_grpo/adapter"))
    g.add_argument("--anchor-frac", type=float, default=0.3)
    g.add_argument("--steps", type=int, default=150)
    g.add_argument("--batch", type=int, default=4)
    g.add_argument("--grad-accum", type=int, default=4)
    g.add_argument("--num-generations", type=int, default=8)
    g.add_argument("--max-comp-len", type=int, default=96)
    g.add_argument("--lr", type=float, default=1e-5)
    g.add_argument("--beta", type=float, default=0.02)
    g.add_argument("--temp", type=float, default=1.0)
    g.add_argument("--seed", type=int, default=42)

    args = p.parse_args()
    {"score": run_score, "grpo": run_grpo}[args.mode](args)