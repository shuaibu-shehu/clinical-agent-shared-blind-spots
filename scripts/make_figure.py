"""Draw the team-coverage chart from results/2_shared_blind_spots.txt (light and dark versions).

Usage: python -I scripts/make_figure.py results/2_shared_blind_spots.txt figures
Needs matplotlib (pip install matplotlib).
"""
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

THEMES = {
    "light": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6",
                  observed="#257de0", independent="#f47230"),
    "dark": dict(surface="#191919", text="#efefef", muted="#9c9c9c", grid="#333333",
                 observed="#338ced", independent="#e76624"),
}


def read_team_coverage(path):
    rows = re.findall(r"(\d) vendor\(s\): observed ([\d.]+), if misses were independent ([\d.]+)",
                      open(path, encoding="utf-8").read())
    assert len(rows) == 4, "expected four team sizes"
    return [(int(k), float(o) * 100, float(i) * 100) for k, o, i in rows]


def label(v):
    return "<0.05%" if v < 0.05 else f"{v:.1f}%"


def draw(rows, theme, out):
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])
    width, gap = 0.36, 0.02
    xs = range(len(rows))
    series = [("Observed", 1, t["observed"], -1), ("If agents' misses were independent", 2, t["independent"], 1)]
    for name, col, color, side in series:
        pos = [x + side * (width + gap) / 2 for x in xs]
        vals = [r[col] for r in rows]
        ax.bar(pos, vals, width=width, color=color, label=name, zorder=2)
        for p, v in zip(pos, vals):
            ax.text(p, v + 0.3, label(v), ha="center", va="bottom", fontsize=9, color=t["text"])
    ax.set_xticks(list(xs))
    ax.set_xticklabels(["1 developer", "2 developers", "3 developers", "4 developers"], color=t["text"], fontsize=10)
    ax.set_ylabel("Required topics no agent in the team asked (%)", color=t["muted"], fontsize=9.5)
    ax.tick_params(axis="y", colors=t["muted"], labelsize=9, length=0)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 16.5)
    ax.yaxis.grid(True, color=t["grid"], linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["muted"])
    leg = ax.legend(frameon=False, fontsize=9, loc="upper right")
    for txt in leg.get_texts():
        txt.set_color(t["text"])
    fig.text(0.02, 0.965, "A team of agents from different developers still leaves the same gaps",
             fontsize=12.5, fontweight="semibold", color=t["text"], va="top")
    fig.text(0.02, 0.905, "Best agent from each developer, teams of 1 to 4 developers (averaged over every team of that size). "
             "KlinikeBench, strict rule.", fontsize=8.5, color=t["muted"], va="top")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.8, bottom=0.1)
    fig.savefig(out, facecolor=t["surface"])
    plt.close(fig)


if __name__ == "__main__":
    src, folder = sys.argv[1], sys.argv[2]
    data = read_team_coverage(src)
    for theme in THEMES:
        path = os.path.join(folder, f"team_coverage_{theme}.png")
        draw(data, theme, path)
        print("wrote", path)
