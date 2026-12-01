# figures.py - the figures of the README, which the training notebook draws from the training logs, the evaluation
# summaries and the saved probability maps.
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"effunet": "EfficientNet U-Net", "u2net": "U²-Net", "unet": "U-Net"}
COLORS = {"effunet": "#2a78d6", "u2net": "#eb6834", "unet": "#1baf7a"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "legend.frameon": False, "figure.constrained_layout.use": True})
SIZE = (7, 4)                                         # every chart has the same size, so they pair in the README


def curves(logs, path):
    """validation IoU after every epoch, from logs = {model: training log}"""
    fig, ax = plt.subplots(figsize=SIZE)
    for m, log in logs.items():
        e = [h["epoch"] for h in log["history"]]
        v = [h["val"]["iou"] for h in log["history"]]
        ax.plot(e, v, color=COLORS[m], lw=2, label=NAMES[m])
        b = log["best_epoch"]
        ax.plot([b], [v[b - 1]], "o", ms=8, color=COLORS[m], mec="white", mew=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation IoU")
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def scores(summaries, path, metrics=("iou", "precision", "recall", "dice")):
    """test metrics of every model on P3M-500-P and P3M-500-NP, from summaries = {model: evaluation summary}, drawn as
    dots because the axis does not start at zero"""
    labels = {"iou": "IoU", "precision": "Precision", "recall": "Recall", "dice": "Dice"}
    fig, axes = plt.subplots(1, 2, figsize=SIZE, sharey=True, sharex=True)
    vals = [s[k][m] for s in summaries.values() for k in ("p500p", "p500np") for m in metrics]
    lo = max(0.0, np.floor((min(vals) - 0.01) * 50) / 50)
    for ax, key in zip(axes, ("p500p", "p500np")):
        off = np.linspace(0.18, -0.18, len(summaries))
        for j, (m, s) in enumerate(summaries.items()):
            y = np.arange(len(metrics))[::-1] + off[j]
            ax.plot([s[key][k] for k in metrics], y, "o", ms=8, color=COLORS[m], mec="white", mew=1.5, label=NAMES[m])
        ax.set_yticks(range(len(metrics))[::-1], [labels[k] for k in metrics])
        ax.set_title(next(iter(summaries.values()))[key]["set"], color=INK)
        ax.set_xlim(lo, 1.005)
        ax.grid(axis="y", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=len(summaries))
    fig.savefig(path)
    plt.close(fig)


def cutout(img, prob, cell=8):
    """the image kept where the mask (prob >= 0.5) is foreground, on a light checkerboard elsewhere"""
    h, w = prob.shape
    board = np.where(((np.arange(h)[:, None] // cell + np.arange(w)[None] // cell) % 2)[..., None], 236, 255)
    return np.where((prob >= 128)[..., None], img, board).astype(np.uint8)


def examples(images, alpha, probs, rows, path):
    """for each chosen image, the image, the ground-truth cut-out and every model's cut-out, from
    probs = {model: (N,H,W) uint8 probability maps}"""
    cols = ["Image", "Ground truth"] + [NAMES[m] for m in probs]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(1.7 * len(cols), 1.7 * len(rows)))
    for r, i in enumerate(rows):
        panels = [images[i], cutout(images[i], alpha[i])] + [cutout(images[i], p[i]) for p in probs.values()]
        for c, im in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(cols[c], fontsize=9, color=INK)
    fig.savefig(path)
    plt.close(fig)


def architecture(path):
    """Figure 1 of the README, the EfficientNet U-Net drawn as a U with the encoder going down on the left and the
    decoder going up on the right"""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.set_xlim(0, 10); ax.set_ylim(-0.2, 7.2); ax.axis("off")
    enc = ("#dbe9f9", "#2a78d6"); dec = ("#fbe1d6", "#eb6834"); grey = ("#f1f0ec", "#8a8984")

    def box(x, y, w, text, colors, h=0.62, size=8.5):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=colors[0], ec=colors[1], lw=1.2))
        ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK)

    def arrow(x0, y0, x1, y1, dashed=False, color=MUTED):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1,
                                                           ls=(0, (3, 2)) if dashed else "-", shrinkA=0, shrinkB=0))

    levels = [(2, "1/2", 16, 32), (3, "1/4", 24, 64), (4, "1/8", 40, 128), (5, "1/16", 112, 256)]
    ys = {1: 6.4, 2: 5.3, 3: 4.2, 4: 3.1, 5: 2.0, 6: 0.6}
    xe, xd, w = 1.9, 6.4, 2.3
    box(xe, ys[1], w, "Input image\n320 × 320", grey)
    box(xd, ys[1], w, "Level 1 · 16 ch", dec)
    box(9.0, ys[1], 1.4, "Mask", grey)
    arrow(xe + w / 2, ys[1], xd - w / 2, ys[1], dashed=True)
    ax.text((xe + xd) / 2, ys[1] + 0.12, "2 × Conv-BN-ReLU", ha="center", va="bottom", fontsize=7.5, color=MUTED)
    arrow(xd + w / 2, ys[1], 9.0 - 0.7, ys[1])
    arrow(xe, ys[1] - 0.31, xe, ys[2] + 0.31)
    for n, scale, ce, cd in levels:
        box(xe, ys[n], w, f"Level {n} · {scale} · {ce} ch", enc)
        box(xd, ys[n], w, f"Level {n} · {cd} ch", dec)
        arrow(xe + w / 2, ys[n], xd - w / 2, ys[n], dashed=True)
        box(9.0, ys[n], 1.4, "Side output\n(training only)", grey, size=7)
        arrow(xd + w / 2, ys[n], 9.0 - 0.7, ys[n], color="#b5b4ae")
        if n < 5:
            arrow(xe, ys[n] - 0.31, xe, ys[n + 1] + 0.31)
        arrow(xd, ys[n] + 0.31, xd, ys[n - 1] - 0.31)
    box((xe + xd) / 2, ys[6], w, "Level 6 · 1/32 · 320 ch", enc)
    arrow(xe, ys[5] - 0.31, (xe + xd) / 2 - w / 2, ys[6])
    arrow((xe + xd) / 2 + w / 2, ys[6], xd, ys[5] - 0.31)
    ax.text(xe, 7.05, "Encoder: EfficientNet-B0 (ImageNet)", ha="center", fontsize=9, color="#2a78d6", weight="bold")
    ax.text(xd, 7.05, "Decoder", ha="center", fontsize=9, color="#eb6834", weight="bold")
    ax.text(9.0, 7.05, "Outputs", ha="center", fontsize=9, color=MUTED, weight="bold")
    ax.text((xe + xd) / 2, -0.15, "each decoder level: upsample ×2 (nearest) → concatenate the dashed input → "
            "Conv-BN-ReLU → 2 residual blocks", ha="center", fontsize=7.5, color=MUTED)
    fig.savefig(path)
    plt.close(fig)
