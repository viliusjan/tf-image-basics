"""Learning curves drawn from the existing logs in logs/ (no training here).

Usage: python scripts/plot_curves.py        (needs matplotlib; made with 3.11.2)
Writes docs/mnist_curves.png, docs/cifar10_curves.png, docs/cifar100_curves.png.
"""
import re
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
LOGS, OUT = ROOT / "logs", ROOT / "docs"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def mnist_epochs(name):
    """[(train %, val %)] per epoch from a mnist.py log ("Epocha N: treniravimo X%, validacijos Y%")."""
    text = (LOGS / name).read_text(encoding="utf-8", errors="replace")
    return [(float(t), float(v)) for t, v in re.findall(r"Epocha \d+: treniravimo ([\d.]+)%, validacijos ([\d.]+)%", text)]


def keras_epochs(name):
    """[(train %, val %)] per epoch from the final Keras progress line of each epoch."""
    text = (LOGS / name).read_text(encoding="utf-8", errors="replace")
    pairs = re.findall(r"- accuracy: ([\d.]+) - loss: [\d.]+ - val_accuracy: ([\d.]+)", text)
    return [(float(t) * 100, float(v) * 100) for t, v in pairs]


def plot(series, title, path):
    """series: [(label, values, colour, linestyle)], one line each, labelled at its right end."""
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=150)
    lo = min(min(ys) for _, ys, _, _ in series) // 5 * 5
    ylim = (lo, 100 if lo >= 80 else min(100, max(max(ys) for _, ys, _, _ in series) // 5 * 5 + 10))
    gap = 0.06 * (ylim[1] - ylim[0])  # end labels closer than this get pushed apart
    ends, last = {}, None
    for label, ys, _, _ in sorted(series, key=lambda s: s[1][-1]):
        last = ys[-1] if last is None else max(ys[-1], last + gap)
        ends[label] = last
    for label, ys, colour, style in series:
        xs = range(1, len(ys) + 1)
        ax.plot(xs, ys, color=colour, linestyle=style, linewidth=2, label=label)
        ax.annotate(f"{label} {ys[-1]:.2f}%", (len(ys), ends[label]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("epoch", color=MUTED)
    ax.set_ylabel("accuracy (%)", color=MUTED)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fixed = mnist_epochs("mnist-numpy_final_test.log")
    wrong = mnist_epochs("mnist-numpy_iter3_lr0.3_val.log")
    c10 = keras_epochs("cifar10_improved_test.log")
    c100 = keras_epochs("cifar100_improved_test.log")
    assert (len(fixed), len(wrong), len(c10), len(c100)) == (20, 20, 20, 15), "unexpected epoch count in a log"
    plot([("fixed, train", [t for t, _ in fixed], BLUE, "--"),
          ("fixed, validation", [v for _, v in fixed], BLUE, "-"),
          ("wrong gradient, validation", [v for _, v in wrong], ORANGE, "-")],
         "MNIST, NumPy MLP: mini-batch SGD, lr 0.3, batch 64, seed 42", OUT / "mnist_curves.png")
    for data, title, name in [(c10, "CIFAR-10 CNN, 2026 run: Adam 1e-3, cosine decay, seed 42", "cifar10_curves.png"),
                              (c100, "CIFAR-100 CNN, 2026 run: AdamW 1e-3, cosine decay, 15 epochs, seed 42", "cifar100_curves.png")]:
        plot([("train (during epoch, augmented)", [t for t, _ in data], BLUE, "--"),
              ("validation", [v for _, v in data], BLUE, "-")], title, OUT / name)
    print("wrote", ", ".join(p.name for p in sorted(OUT.glob("*_curves.png"))))
