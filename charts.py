"""Build README charts from results/*.json and the loss logs. Run: .venv/bin/python charts.py -> charts/*.png"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE, FT = "#eb6834", "#2a78d6"  # categorical slots 2 and 1 (validated: CVD ΔE 24.7)
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.dpi": 200})
R = lambda n: json.load(open(f"results/{n}.json"))
Path("charts").mkdir(exist_ok=True)


def finish(ax, fig, name, title, subtitle):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.text(0.01, 0.97, title, fontsize=14, weight="bold", va="top")
    fig.text(0.01, 0.905, subtitle, fontsize=10, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(f"charts/{name}.png")
    plt.close(fig)


def by_difficulty():
    levels = ["easy", "medium", "hard", "extra", "all"]
    b, f = R("base_zeroshot_test")["by_hardness"], R("ft_r16_nall_test")["by_hardness"]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x, w = range(len(levels)), 0.38
    for off, d, c, lab in ((-w / 2, b, BASE, "Base (zero-shot)"), (w / 2, f, FT, "Fine-tuned (QLoRA r16)")):
        bars = ax.bar([i + off for i in x], [d[h]["acc"] for h in levels], w - 0.03, color=c, label=lab)
        ax.bar_label(bars, fmt="%.1f", fontsize=9, color=INK2, padding=2)
    ax.set_xticks(list(x), [f"{h}\n(n={b[h]['n']})" for h in levels])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Execution accuracy (%)")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    finish(ax, fig, "accuracy_by_difficulty", "Fine-tuning helps most on hard queries",
           "Spider test set: 2,147 questions on 40 databases unseen in training")


def data_scaling():
    n = [0, 800, 2800, 6700]
    runs = ["base_zeroshot", "ft_r16_n1000", "ft_r16_n3000", "ft_r16_nall"]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for suffix, c, lab in (("_test", FT, "Test (2,147)"), ("", BASE, "Dev (1,034)")):
        y = [R(r + suffix)["exec_acc"] for r in runs]
        ax.plot(n, y, color=c, lw=2, marker="o", ms=8, mec=SURFACE, mew=2, label=lab)
        ax.annotate(f"{y[-1]:.1f}%", (n[-1], y[-1]), xytext=(8, -9 if suffix else 9), textcoords="offset points", va="center",
                    fontsize=9, color=INK2)
        ax.annotate(lab, (n[1], y[1]), xytext=(6, 10 if suffix else -16), textcoords="offset points",
                    fontsize=9, color=INK2)
    ax.set_xticks(n, ["0\n(base)", "800", "2,800", "6,700"])
    ax.set_xlabel("Training examples")
    ax.set_ylabel("Execution accuracy (%)")
    ax.set_ylim(50, 80)
    ax.set_xlim(-300, 7600)
    ax.legend(frameon=False, loc="lower right")
    finish(ax, fig, "data_scaling", "Accuracy keeps climbing with more training data",
           "QLoRA rank 16, 2 epochs. No plateau yet, so more data is the next lever")


def loss_curve():
    h = json.load(open("preds/ft_r16_nall_loss.json"))
    tr = [(x["step"], x["loss"]) for x in h if "loss" in x]
    ev = [(x["step"], x["eval_loss"]) for x in h if "eval_loss" in x]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(*zip(*tr), color=BASE, lw=2, label="Train loss")
    ax.plot(*zip(*ev), color=FT, lw=2, marker="o", ms=8, mec=SURFACE, mew=2, label="Validation loss (200 held-out)")
    ax.set_xlabel("Step (batch 16)")
    ax.set_ylabel("Loss (SQL tokens only)")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, loc="upper right")
    finish(ax, fig, "loss_curve", "Validation loss falls steadily, no overfitting",
           "QLoRA r16 on ~6.7k examples, 2 epochs, 62 min on one free T4")


def errors():
    e = json.load(open("results/error_analysis.json"))
    b, f = e["base_zeroshot_test"]["counts"], e["ft_r16_nall_test"]["counts"]
    cats = sorted(set(b) | set(f), key=lambda c: b.get(c, 0) + f.get(c, 0))
    fig, ax = plt.subplots(figsize=(8, 5))
    y, h = range(len(cats)), 0.38
    for off, d, c, lab in ((h / 2, b, BASE, "Base (zero-shot)"), (-h / 2, f, FT, "Fine-tuned (QLoRA r16)")):
        bars = ax.barh([i + off for i in y], [d.get(k, 0) for k in cats], h - 0.03, color=c, label=lab)
        ax.bar_label(bars, fontsize=9, color=INK2, padding=3)
    ax.set_yticks(list(y), cats)
    ax.set_xlabel("Failed questions (of 2,147)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.text(0.01, 0.97, "Where the models fail", fontsize=14, weight="bold", va="top")
    fig.text(0.01, 0.915, f"Spider test, failures by category (rule-based): {sum(b.values())} → {sum(f.values())} total",
             fontsize=10, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig("charts/error_categories.png")
    plt.close(fig)


if __name__ == "__main__":
    by_difficulty(); data_scaling(); loss_curve(); errors()
    print("wrote", sorted(p.name for p in Path("charts").glob("*.png")))
