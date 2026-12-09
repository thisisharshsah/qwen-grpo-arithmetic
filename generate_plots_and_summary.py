"""Generate training reward, accuracy comparison, and qualitative analysis artifacts."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def eval_split(val_rows, pred_csv):
    preds = {r["id"]: int(r["answer"]) for r in load_csv(pred_csv)}
    out = {}
    for level in ("all", "easy", "medium", "hard"):
        sub = [r for r in val_rows if level == "all" or r["difficulty"] == level]
        out[level] = 100.0 * sum(int(r["answer"]) == preds[r["id"]] for r in sub) / len(sub)
    out["invalid"] = sum(v == -999999 for v in preds.values())
    return out


def plot_rewards(out_dir):
    runs = [
        ("Supplied GRPO Baseline (qv8, 540k)", "experiments/run/history.json", "#6b7280"),
        ("SFT-1ep (full) + GRPO (qkvo7, 946k)", "experiments/exp_sft1_grpo/history.json", "#2563eb"),
        ("SFT-1ep (two_step) + GRPO (qkvo7, 946k)", "experiments/exp_sft1_twostep_grpo/history.json", "#16a34a"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for label, path, color in runs:
        p = Path(path)
        if not p.exists():
            continue
        hist = json.loads(p.read_text())
        pts = [(r["step"], r["reward"]) for r in hist if "reward" in r]
        zpts = [(r["step"], r["frac_reward_zero_std"]) for r in hist if "frac_reward_zero_std" in r]
        if pts:
            ax1.plot(*zip(*pts), marker="o", markersize=3, linewidth=1.8, label=label, color=color)
        if zpts:
            ax2.plot(*zip(*zpts), marker="s", markersize=3, linewidth=1.6, label=label, color=color)

    ax1.set_title("GRPO Mean Sampled Reward")
    ax1.set_xlabel("Optimizer Step")
    ax1.set_ylabel("Mean Reward")
    ax1.set_ylim(0.0, 1.05)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_title("Fraction of Zero-Variance Groups")
    ax2.set_xlabel("Optimizer Step")
    ax2.set_ylabel("frac_reward_zero_std")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "reward_curves.png", dpi=180)
    plt.close(fig)


def plot_accuracy(val_rows, out_dir):
    models = [
        ("Frozen Base\n(0 params)", "results/base_validation.csv"),
        ("GRPO Baseline\n(qv8, 541k)", "results/grpo_validation.csv"),
        ("SFT-1ep full\n(qkvo7, 946k)", "results/exp_sft1_qkvo7_full_val.csv"),
        ("SFT-1ep+GRPO\n(full, 946k)", "results/exp_sft1_grpo_val.csv"),
        ("SFT-1ep qvmlp2\n(full, 965k)", "results/exp_sft1_qvmlp2_full_val.csv"),
        ("SFT-1ep two_step\n(qkvo7, 946k)", "results/exp_sft1_qkvo7_twostep_val.csv"),
        ("Final SFT+GRPO\n(two_step, 946k)", "results/exp_sft1_twostep_grpo_val.csv"),
    ]
    metrics = [(name, eval_split(val_rows, path)) for name, path in models if Path(path).exists()]
    levels = ["all", "easy", "medium", "hard"]
    colors = ["#111827", "#16a34a", "#2563eb", "#dc2626"]
    x = list(range(len(metrics)))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (lvl, col) in enumerate(zip(levels, colors)):
        vals = [m[lvl] for _, m in metrics]
        offs = [xi + (i - 1.5) * width for xi in x]
        bars = ax.bar(offs, vals, width=width, label=lvl.capitalize(), color=col, alpha=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.0f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _ in metrics], fontsize=8.5)
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_ylim(0, 116)
    ax.set_title("Validation Accuracy Across Baselines, Controlled Variations, and Final Model (n=300)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", ncol=4, frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "accuracy_comparison.png", dpi=180)
    plt.close(fig)
    return metrics


def write_summary(val_rows, metrics, out_dir):
    base_tr = {r["id"]: r for r in load_jsonl("results/base_validation.jsonl")}
    grpo_tr = {r["id"]: r for r in load_jsonl("results/grpo_validation.jsonl")}
    fin_tr = {r["id"]: r for r in load_jsonl("results/exp_sft1_twostep_grpo_val.jsonl")}

    lines = ["# Project 2 Experiment Summary\n", "| Model | Overall | Easy | Medium | Hard | Invalid |", "|---|---:|---:|---:|---:|---:|"]
    for name, m in metrics:
        clean = name.replace("\n", " ")
        lines.append(f"| {clean} | {m['all']:.2f}% | {m['easy']:.2f}% | {m['medium']:.2f}% | {m['hard']:.2f}% | {m['invalid']} |")

    lines.append("\n## Representative Successes (Base/Baseline Wrong -> Final Model Correct)\n")
    shown = 0
    for r in val_rows:
        g = int(r["answer"])
        rid = r["id"]
        if r["difficulty"] in ("medium", "hard") and base_tr[rid]["prediction"] != g and fin_tr[rid]["prediction"] == g:
            lines.append(f"- **{rid} ({r['difficulty']})** `{r['expression']}` = `{g}`")
            lines.append(f"  - Base: `{base_tr[rid]['completion']}` | GRPO Baseline: `{grpo_tr[rid]['completion']}`")
            lines.append(f"  - Final: `{fin_tr[rid]['completion'].replace(chr(10), ' / ')}`")
            shown += 1
            if shown >= 3:
                break

    lines.append("\n## Representative Failures (Final Model Remaining Errors)\n")
    for r in val_rows:
        g = int(r["answer"])
        rid = r["id"]
        if fin_tr[rid]["prediction"] != g:
            lines.append(f"- **{rid} ({r['difficulty']})** `{r['expression']}` (gold=`{g}`, pred=`{fin_tr[rid]['prediction']}`): `{fin_tr[rid]['completion'].replace(chr(10), ' / ')}`")

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    out_dir = Path("plots")
    out_dir.mkdir(parents=True, exist_ok=True)
    val_rows = load_csv("data/validation.csv")
    plot_rewards(out_dir)
    metrics = plot_accuracy(val_rows, out_dir)
    write_summary(val_rows, metrics, out_dir)


if __name__ == "__main__":
    main()
