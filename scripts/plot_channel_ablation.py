import argparse
import csv
import re
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

CHANNELS = {
    "all16": 32,
    "spread8": 16,
    "spread4": 8,
    "spread2": 4,
    "single1": 2,
    "cluster8": 16,
    "left16": 16,
    "right16": 16,
}
SPREAD = ["all16", "spread8", "spread4", "spread2", "single1"]
PLACEMENTS = {
    "all16": "All 32 (baseline)",
    "spread8": "Every 2nd, both wrists",
    "cluster8": "Half ring, both wrists",
    "right16": "Right wrist only",
    "left16": "Left wrist only",
}
MODELS = {"tds": ("TDS", "#257de0"), "lstm": ("LSTM", "#f47230")}


def final_metric(log: str, name: str) -> float | None:
    values = re.findall(rf"'{name}': ([\d.]+)", log)
    return float(values[-1]) if values else None


def style(ax: plt.Axes, grid_axis: str) -> None:
    ax.grid(axis=grid_axis, color="#e5e5e5", lw=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.tick_params(colors="#666666")
    ax.legend(frameon=False)


def plot_channels(results: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for model, (label, color) in MODELS.items():
        points = [(CHANNELS[p], results[model, p]) for p in SPREAD if (model, p) in results]
        if points:
            ax.plot(*zip(*points), color=color, lw=2, marker="o", ms=7, label=label)
    ticks = [CHANNELS[p] for p in SPREAD]
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, labels=[str(t) for t in ticks])
    ax.minorticks_off()
    ax.invert_xaxis()
    ax.set_ylim(0, 100)
    ax.set_xlabel("Number of electrode channels (both bands)")
    ax.set_ylabel("Test CER (%)")
    style(ax, "y")
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"figure1_cer_vs_channels.{ext}", dpi=200)


def plot_placement(results: dict, out: Path) -> None:
    groups = [p for p in PLACEMENTS if all((m, p) in results for m in MODELS)]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for i, (model, (label, color)) in enumerate(MODELS.items()):
        y = [g + (i - 0.5) * 0.4 for g in range(len(groups))]
        cer = [results[model, p] for p in groups]
        ax.barh(y, cer, height=0.36, color=color, label=label)
        for yi, c in zip(y, cer):
            ax.text(c + 1, yi, f"{c:.1f}", va="center", fontsize=8)
    ax.set_yticks(range(len(groups)), labels=[PLACEMENTS[p] for p in groups])
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.axhline(0.5, color="#cccccc", lw=1)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Test CER (%)")
    style(ax, "x")
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"figure2_placement.{ext}", dpi=200)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("logs/channel_ablation"))
    args = parser.parse_args()

    results = {}
    val_cer = {}
    for run in args.runs:
        model, preset = run.name.split("_", 1)
        log = (run / "train.log").read_text(errors="ignore")
        test = final_metric(log, "test/CER")
        if test is not None:
            results[model, preset] = test
            val_cer[model, preset] = final_metric(log, "val/CER")

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "preset", "channels", "val_cer", "test_cer"])
        for model, preset in sorted(results, key=lambda r: (r[0], list(CHANNELS).index(r[1]))):
            val, test = val_cer[model, preset], results[model, preset]
            writer.writerow([model, preset, CHANNELS[preset], f"{val:.2f}", f"{test:.2f}"])

    plot_channels(results, args.out)
    plot_placement(results, args.out)


if __name__ == "__main__":
    main()
