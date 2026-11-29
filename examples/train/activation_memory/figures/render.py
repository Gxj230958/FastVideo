# SPDX-License-Identifier: Apache-2.0
"""Rebuild the project report figures with Python and Matplotlib."""
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parent
DATA = OUT.parent / "role_schedule"
INK = "#182b3a"
MUTED = "#4c6070"
BLUE = "#22658a"
RUST = "#9b4828"
RULE = "#cbd5db"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": MUTED, "axes.edgecolor": RULE,
    "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "fastvideo-wan",
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def save(fig, name):
    for fmt in ("svg", "pdf"):
        metadata = {"Date": None} if fmt == "svg" else {"CreationDate": None}
        path = OUT / f"{name}.{fmt}"
        fig.savefig(path, metadata=metadata)
        if fmt == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def ascend_pairs(sample):
    with (DATA / "processes.csv").open() as stream:
        times = {(r["card"], r["schedule"]): float(r["step_ms"]) for r in csv.DictReader(stream)
                 if r["mode"] == "timing" and r["sample"] == sample}
    return [(times[card, "original"], times[card, "sequential"]) for card in sorted({c for c, _ in times})]


def gpu_pairs(condition, prefix, rounds):
    def process_time(run, schedule):
        path = DATA / "h200" / "raw" / condition / f"{prefix}_r{run}_{schedule}.json"
        return mean(step["step_ms"] for step in json.loads(path.read_text())["steps"])

    return [(process_time(run, "A"), process_time(run, "B")) for run in range(1, rounds + 1)]


def schedule_effect():
    groups = [
        ("Hiker", ascend_pairs("hiker"), 4.6),
        ("Cosmos", ascend_pairs("cosmos"), 3.8),
        ("Full device · transferred", gpu_pairs("normal", "L1", 4), 2.1),
        ("Full device · local", gpu_pairs("normal", "L2", 4), 1.3),
        ("65 GiB cap · transferred", gpu_pairs("pressure", "cap65_L1", 3), 0.5),
    ]
    fig = plt.figure(figsize=(7.15, 3.16))
    ax = fig.add_axes([.259, .19, .487, .73])
    ax.set(xlim=(-61, 11), ylim=(-.02, 5.42), yticks=[], xticks=[-60, -40, -20, 0, 10])
    ax.set_xlabel("Change in mean update time (%)", labelpad=5)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.tick_params(length=3)
    ax.grid(axis="x", color="#e6eaec", lw=.6)
    ax.axvline(0, color=MUTED, lw=.85)
    trans = ax.get_yaxis_transform()
    def label(x, y, s, **kwargs):
        ax.text(x, y, s, transform=trans, clip_on=False, va="center", **kwargs)

    for y, name in [(5.2, "Ascend 910B2C"), (2.75, "NVIDIA H200 · Hiker")]:
        label(-.50, y, name, weight="bold", fontsize=9.1)
    label(.03, 5.2, "← Faster", color=MUTED, fontsize=7.4)
    label(.99, 5.2, "Slower →", ha="right", color=MUTED, fontsize=7.4)
    label(1.27, 5.32, "Mean step (ms)", ha="center", weight="bold")
    for x, name in [(1.19, "Original"), (1.46, "Early")]:
        label(x, 4.99, name, ha="right", color=MUTED, fontsize=7.4)
    for label_text, pairs, y in groups:
        a, b = map(mean, zip(*pairs))
        effect = 100 * (b / a - 1)
        color = RUST if effect > 0 else BLUE
        ax.barh(y, effect, height=.32, color=color, zorder=2)
        offsets = [(i - (len(pairs) - 1) / 2) * .083 for i in range(len(pairs))]
        for (old, early), dy in zip(pairs, offsets):
            ax.plot(100 * (early / old - 1), y + dy, "o", ms=4, mfc="white", mec=INK, mew=.75, zorder=3)
        ax.text(-6.4 if abs(effect) < 1 else -2.8, y, f"{effect:+.1f}%".replace("-", "−"), va="center", ha="right",
                fontsize=7.2, color="white" if effect < -15 else INK, weight="bold")
        label(-.50, y, label_text, fontsize=8)
        for x, value in [(1.19, a), (1.46, b)]:
            label(x, y, f"{value:,.0f}", ha="right", fontsize=8)
    save(fig, "schedule_effect")


def graph_lifetimes():
    fig, ax = plt.subplots(figsize=(7.15, 2.9))
    fig.subplots_adjust(left=.025, right=.99, top=.98, bottom=.08)
    ax.set(xlim=(-1.17, 5.07), ylim=(-.06, 3.6))
    ax.axis("off")
    phases = {"sf": ("Student loss", BLUE, "#e9f2f7"), "sb": ("Student backward", BLUE, "#e9f2f7"),
              "cf": ("Critic loss", RUST, "#f9efe8"), "cb": ("Critic backward", RUST, "#f9efe8"),
              "opt": ("Clip + update", MUTED, "#eef1f3")}
    for title, top, order in [
        ("(a)  Original schedule", 3.28, ["sf", "cf", "sb", "cb", "opt"]),
        ("(b)  Early student backward", 1.55, ["sf", "sb", "cf", "cb", "opt"]),
    ]:
        ax.text(-1.13, top, title, weight="bold", fontsize=9.4, va="center")
        for col, phase in enumerate(order):
            name, color, fill = phases[phase]
            ax.add_patch(Rectangle((col+.015, top-.59), .95, .41, facecolor=fill, edgecolor=RULE, lw=.55))
            ax.text(col+.49, top-.39, name, va="center", ha="center", fontsize=7.5, color=color, weight="medium")
        for role, delta in (("Student", .83), ("Critic", 1.12)):
            letter = role[0].lower()
            first, last = order.index(letter+"f"), order.index(letter+"b")
            y = top - delta
            ax.text(-.09, y, role+" graph", ha="right", va="center", color=MUTED, fontsize=7.7)
            ax.plot([.03, 3.94], [y, y], color="#e4e9ec", lw=.75, zorder=0)
            ax.add_patch(Rectangle((first+.03, y-.055), last-first+.91, .11, color=phases[letter+"f"][1], lw=0))
    save(fig, "graph_lifetimes")


if __name__ == "__main__":
    schedule_effect()
    graph_lifetimes()
