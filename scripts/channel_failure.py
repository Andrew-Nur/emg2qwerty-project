import argparse
import csv
import random
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from torch.utils.data import ConcatDataset, DataLoader

from emg2qwerty.channel_ablation import (
    ChannelSubsetLSTMCTCModule,
    ChannelSubsetTDSConvCTCModule,
)
from emg2qwerty.data import WindowedEMGDataset
from emg2qwerty.transforms import Compose, LogSpectrogram, ToTensor

matplotlib.use("Agg")

MODULES = {"tds": ChannelSubsetTDSConvCTCModule, "lstm": ChannelSubsetLSTMCTCModule}
COLORS = {"tds": "#257de0", "lstm": "#f47230"}
ELECTRODES = [f"{band}{i}" for band in "LR" for i in range(16)]
FAILED = [2, 4, 8, 16]
DRAWS = 10


def test_loader(root: Path) -> DataLoader:
    sessions = OmegaConf.load("config/user/single_user.yaml").dataset.test
    transform = Compose([ToTensor(), LogSpectrogram(n_fft=64, hop_length=16)])
    dataset = ConcatDataset(
        WindowedEMGDataset(
            root / f"{s.session}.hdf5",
            transform=transform,
            window_length=8000,
            padding=(1800, 200),
            jitter=False,
        )
        for s in sessions
    )
    windows = [dataset[i] for i in range(len(dataset))]
    return DataLoader(windows, batch_size=32, collate_fn=WindowedEMGDataset.collate)


def evaluate(name: str, checkpoint: Path, loader: DataLoader) -> list[tuple]:
    module = MODULES[name].load_from_checkpoint(
        checkpoint, channels=list(range(16)), n_fft=64
    )
    hidden = torch.zeros(32, dtype=torch.bool)
    mask = hidden.view(1, 1, 2, 16, 1)
    module.model[0].register_forward_hook(lambda m, i, out: out.masked_fill(mask, 0))

    trainer = pl.Trainer(
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    def run(electrodes: list[int]) -> tuple:
        hidden.zero_()
        hidden[electrodes] = True
        cer = trainer.test(module, dataloaders=loader, verbose=False)[0]["test/CER"]
        failed = " ".join(ELECTRODES[e] for e in electrodes)
        print(name, failed, f"{cer:.2f}")
        return name, len(electrodes), failed, cer

    rng = random.Random(0)
    rows = [run([])]
    rows += [run([e]) for e in range(32)]
    rows += [run(rng.sample(range(32), k)) for k in FAILED for _ in range(DRAWS)]
    return rows


def plot_importance(rows: list[tuple], models: list[str], out: Path) -> None:
    increase = {}
    for name in models:
        base = next(cer for m, k, _, cer in rows if m == name and k == 0)
        single = {failed: cer - base for m, k, failed, cer in rows if m == name and k == 1}
        increase[name] = torch.tensor([single[e] for e in ELECTRODES]).view(2, 16)
    vmax = max(x.max().item() for x in increase.values())

    fig, axes = plt.subplots(len(models), 1, figsize=(7, 1.4 * len(models) + 0.6), squeeze=False)
    axes = axes[:, 0]
    for ax, name in zip(axes, models):
        image = ax.imshow(increase[name], cmap="Blues", vmin=0, vmax=vmax)
        ax.set_title(name.upper(), loc="left", fontsize=10)
        ax.set_yticks([0, 1], labels=["Left", "Right"])
        ax.set_xticks(range(16))
        ax.tick_params(length=0, colors="#666666")
        ax.spines[:].set_visible(False)
    axes[-1].set_xlabel("Electrode")
    fig.colorbar(image, ax=axes, label="CER increase (points)", shrink=0.9)
    fig.savefig(out / "electrode_importance.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "electrode_importance.pdf", bbox_inches="tight")


def plot_failures(rows: list[tuple], models: list[str], out: Path) -> None:
    ks = [0, 1] + FAILED
    x = range(len(ks))
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for name in models:
        cers = [[cer for m, n, _, cer in rows if m == name and n == k] for k in ks]
        ax.fill_between(x, [min(c) for c in cers], [max(c) for c in cers],
                        color=COLORS[name], alpha=0.1, lw=0)
        ax.plot(x, [sum(c) / len(c) for c in cers], color=COLORS[name], lw=2,
                marker="o", ms=7, label=name.upper())
    ax.set_xticks(x, labels=[str(k) for k in ks])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Number of failed electrodes (of 32)")
    ax.set_ylabel("Test CER (%)")
    ax.grid(axis="y", color="#e5e5e5", lw=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.tick_params(colors="#666666")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "failed_electrodes.png", dpi=200)
    fig.savefig(out / "failed_electrodes.pdf")


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in MODULES:
        parser.add_argument(f"--{name}", type=Path, help=f"{name} checkpoint")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("logs/channel_failure"))
    args = parser.parse_args()

    models = [name for name in MODULES if getattr(args, name)]
    loader = test_loader(args.data)
    rows = []
    for name in models:
        rows += evaluate(name, getattr(args, name), loader)

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "failure.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "k", "failed", "cer"])
        writer.writerows(rows)
    plot_importance(rows, models, args.out)
    plot_failures(rows, models, args.out)


if __name__ == "__main__":
    main()
