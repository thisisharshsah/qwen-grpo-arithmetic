"""SFT pass with decomposed subtraction/multiplication traces, continuing from an existing adapter.

Targets are built from train.csv only. Rows of the form `a * b - c` are repeated
(--abc-repeat total copies each) to focus training on them; no new problems are generated.
Every trace line is checked in Python before training.

Example trace for 67 * 78 - 68:
    67 * 78 = 67 * 70 + 67 * 8
    67 * 70 = 4690
    67 * 8 = 536
    4690 + 536 = 5226
    5226 - 68 = 5226 - 60 - 8 = 5166 - 8 = 5158
    FINAL: 5158
"""

import argparse
import ast
import csv
import inspect
import json
import operator
import re
import time
from pathlib import Path

from reward import messages, parse_answer
from train_pipeline import PARAM_CAP, _peak_stats, _save_single_adapter, load_base

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def _safe_eval(text):
    """Evaluate an integer expression with +, -, * only (used to verify traces)."""

    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        raise ValueError(f"Unsupported node in {text!r}")

    return ev(ast.parse(text, mode="eval").body)


def sub_steps(a, b):
    """a - b with b split into tens and ones: 7566 - 68 = 7566 - 60 - 8 = 7506 - 8 = 7498."""
    if b < 10 or b % 10 == 0:
        return [f"{a} - {b} = {a - b}"]
    bt, bo = (b // 10) * 10, b % 10
    return [f"{a} - {b} = {a} - {bt} - {bo} = {a - bt} - {bo} = {a - b}"]


def mul_steps(a, b):
    """a * b with b split into tens and ones: 67 * 78 = 67 * 70 + 67 * 8, then each part."""
    if b < 10 or b % 10 == 0:
        return [f"{a} * {b} = {a * b}"]
    bt, bo = (b // 10) * 10, b % 10
    p1, p2 = a * bt, a * bo
    return [
        f"{a} * {b} = {a} * {bt} + {a} * {bo}",
        f"{a} * {bt} = {p1}",
        f"{a} * {bo} = {p2}",
        f"{p1} + {p2} = {a * b}",
    ]


def decomp_trace(expr, ans):
    nums = [int(x) for x in re.findall(r"\d+", expr)]
    pat = re.sub(r"\d+", "N", expr)
    if pat == "N + N":
        steps = [f"{expr} = {ans}"]
    elif pat == "N - N":
        steps = sub_steps(*nums)
    elif pat == "N * N":
        steps = mul_steps(*nums)
    elif pat == "N + N * N":
        a, b, c = nums
        steps = mul_steps(b, c) + [f"{a} + {b * c} = {ans}"]
    elif pat == "N * N - N":
        a, b, c = nums
        steps = mul_steps(a, b) + sub_steps(a * b, c)
    elif pat == "(N - N) * N":
        a, b, c = nums
        steps = sub_steps(a, b) + mul_steps(a - b, c)
    else:
        raise ValueError(f"Unsupported expression pattern: {pat}")
    # Verify: the label matches the expression, and every '=' chain in every line holds.
    assert _safe_eval(expr) == ans, f"Label mismatch for {expr}"
    for line in steps:
        vals = {_safe_eval(part) for part in line.split(" = ")}
        assert len(vals) == 1, f"Bad step {line!r} for {expr}"
    out = "\n".join(steps + [f"FINAL: {ans}"])
    assert parse_answer(out) == ans, f"Trace mismatch for {expr}: {out}"
    return out


def is_abc(expr):
    return re.fullmatch(r"\d+ \* \d+ - \d+", expr.strip()) is not None


def build_records(path, abc_repeat):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    records, n_abc = [], 0
    for r in rows:
        expr, ans = r["expression"], int(r["answer"])
        rec = {
            "prompt": messages(expr),
            "completion": [{"role": "assistant", "content": decomp_trace(expr, ans)}],
        }
        copies = abc_repeat if is_abc(expr) else 1
        n_abc += is_abc(expr)
        records.extend([rec] * copies)
    return rows, records, n_abc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/train.csv"))
    p.add_argument("--init-adapter", type=Path, default=Path("experiments/exp_sft1_twostep_grpo/adapter"))
    p.add_argument("--output", type=Path, default=Path("experiments/exp_sft2_decomp_grpo/sft_stage"))
    p.add_argument("--abc-repeat", type=int, default=8)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    rows, records, n_abc = build_records(a.data, a.abc_repeat)
    print(
        f"train rows: {len(rows)}, a*b-c rows: {n_abc}, "
        f"extra repeated copies: {n_abc * (a.abc_repeat - 1)}, SFT examples: {len(records)}"
    )

    if a.dry_run:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
        seen, lens = set(), []
        for rec in records:
            text = rec["completion"][0]["content"]
            if text not in seen:
                seen.add(text)
                lens.append(len(tok(text, add_special_tokens=False)["input_ids"]) + 1)
        print(f"unique traces: {len(lens)}, max target tokens (incl. EOS): {max(lens)}")
        for r in rows[:: max(1, len(rows) // 6)][:6]:
            print("---", r["expression"])
            print(decomp_trace(r["expression"], int(r["answer"])))
        return

    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(a.seed)
    model, tok, bf16, device = load_base(padding_side="right")
    model = PeftModel.from_pretrained(model, str(a.init_adapter), is_trainable=True)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"SFT Trainable parameters (from {a.init_adapter}): {n:,}")
    assert 0 < n <= PARAM_CAP

    ds = Dataset.from_list(records).shuffle(seed=a.seed)
    sig = inspect.signature(SFTConfig.__init__).parameters
    cfg_kw = dict(
        output_dir=str(a.output),
        num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr,
        warmup_steps=15,
        lr_scheduler_type="cosine",
        bf16=bf16,
        fp16=(device == "cuda" and not bf16),
        max_length=256,
        packing=False,
        dataloader_pin_memory=(device == "cuda"),
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=a.seed,
    )
    if "completion_only_loss" in sig:
        cfg_kw["completion_only_loss"] = True
    trainer = SFTTrainer(model=model, args=SFTConfig(**cfg_kw), processing_class=tok, train_dataset=ds)

    start = time.monotonic()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    trainer.train()
    _save_single_adapter(model, tok, a.output)
    (a.output / "history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    stats = _peak_stats(
        device,
        start,
        n,
        {
            "stage": "sft",
            "init_adapter": str(a.init_adapter),
            "trace_mode": "decomp",
            "abc_repeat": a.abc_repeat,
            "n_examples": len(records),
            "epochs": a.epochs,
            "lr": a.lr,
            "batch": a.batch,
            "grad_accum": a.grad_accum,
            "seed": a.seed,
        },
    )
    (a.output / "stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()