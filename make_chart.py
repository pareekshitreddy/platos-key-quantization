import json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
here = Path(__file__).parent; D = json.load(open(here / "results/quantization.json"))["swaps"]
plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
INK, MUTE, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
B = [16, 8, 4, 3, 2]; rng = np.random.default_rng(0)
fig, ax = plt.subplots(1, 2, figsize=(10.8, 10.8), dpi=150, sharey=True)
fig.subplots_adjust(left=.075, right=.965, top=.70, bottom=.17, wspace=.10)
for a, (d, title) in zip(ax, (("qwen2.5-1.5b>granite3.1-2b", "Qwen2.5-1.5B → Granite-3.1-2B"), ("granite3.1-2b>qwen2.5-1.5b", "Granite-3.1-2B → Qwen2.5-1.5B"))):
    _, inv = np.unique(D[d + "@16"]["answers"], return_inverse=True); n = inv.max() + 1
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n)[inv] for _ in range(4000)])
    for color, key in ((ORANGE, "within"), (BLUE, "both_oldmap")):
        H = [np.array(D[f"{d}@{b}"]["hits"][key if (b != 16 or key == "within") else "both_refit"], float) for b in B]
        y = [100 * h.mean() for h in H]; ci = np.array([np.percentile(100 * (W @ h) / W.sum(1), [2.5, 97.5]) for h in H])
        a.fill_between(range(5), ci[:, 0], ci[:, 1], color=color, alpha=.13, lw=0)
        a.plot(range(5), y, color=color, lw=3, marker="o", ms=10, mec="white", mew=2, solid_capstyle="round", clip_on=False, zorder=3)
        for i in (0, 2, 3): a.annotate(f"{y[i]:.0f}%", (i, y[i]), xytext=((0 if i == 0 else 24, 12) if key == "within" else (0 if i == 0 else -22, -27)), textcoords="offset points", ha="center", color=INK, fontsize=15, fontweight="bold")
        print(d, key, [round(float(v), 1) for v in y])
    a.set_title(title, loc="left", fontsize=17, color=INK, fontweight="bold", pad=14)
    a.set_xticks(range(5), [f"{b}-bit" for b in B], fontsize=14, color=MUTE); a.set_xlim(-.3, 4.3); a.set_ylim(0, 75)
    a.set_yticks(range(0, 71, 10), [f"{v}%" for v in range(0, 71, 10)], fontsize=13, color=MUTE)
    a.grid(axis="y", color=GRID, lw=1); a.set_axisbelow(True); a.tick_params(length=0)
    for s in a.spines.values(): s.set_visible(False)
T = lambda y, s, **k: fig.text(.035, y, s, **{"color": INK, "va": "top", **k})
T(.965, "Fitted at full precision, the rotation\nstill works on 4-bit models", fontsize=30, fontweight="bold", linespacing=1.12)
T(.850, "How often a swapped-in hidden state makes the recipient give the right fact", fontsize=17, color=MUTE)
for x, c, s in ((.035, BLUE, "State from the other model, original rotation"), (.56, ORANGE, "Recipient's own state (ceiling)")):
    fig.add_artist(plt.Line2D([x, x + .03], [.785, .785], color=c, lw=4)); fig.text(x + .04, .785, s, va="center", fontsize=15, color=INK)
T(.115, "Both models compressed to the precision shown. 522 swaps per direction. Shaded areas are 95% intervals.\n"
        "Weights rounded with MLX's quantizer; one model pair. Random rotations scored under 2%.\n"
        "Method: Plato's Key, Stanford Hazy Research (arXiv 2612.33762).", fontsize=13, color=MUTE, linespacing=1.5)
fig.savefig(here / "figures/chart.png", facecolor="white")
