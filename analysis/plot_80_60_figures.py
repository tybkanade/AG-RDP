from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_panel_alignment import require_matplotlib_panel_alignment


CLASS_ORDER = ["AAH/AIS", "MIA", "IAC"]
MODALITY_ORDER = ["CT", "Frozen-section WSI", "Generated postoperative WSI"]
CLASS_COLORS = {"AAH/AIS": "#4C78A8", "MIA": "#8A9AA9", "IAC": "#3A9D8F"}


def configure_plot_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def export_figure(fig, stem: Path):
    require_matplotlib_panel_alignment(
        fig,
        json_out=f"{stem}.alignment.json",
        overlay_svg=f"{stem}.alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(f"{stem}.svg", bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem}.tiff", dpi=600, bbox_inches="tight")
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_mmd(summary_path: Path, output_dir: Path):
    data = pd.read_csv(summary_path)
    required = {
        "epoch", "residual_mean", "residual_sd", "anchor_mean", "anchor_sd",
        "real_real_mean", "real_real_sd",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"MMD summary is missing columns: {sorted(missing)}")

    data = data.sort_values("epoch")
    if data["epoch"].tolist() != list(range(1, 41)):
        raise ValueError("MMD summary must contain epochs 1 through 40 exactly once")

    fig, ax = plt.subplots(figsize=(5.1, 3.35), constrained_layout=True)
    x = data["epoch"].to_numpy()
    series = [
        ("Residual (ours)", "residual_mean", "residual_sd", "#D9534F", "o"),
        ("Anchor", "anchor_mean", "anchor_sd", "#7D8597", "s"),
    ]
    for label, mean_col, sd_col, color, marker in series:
        mean = data[mean_col].to_numpy()
        sd = data[sd_col].to_numpy()
        ax.plot(x, mean, color=color, linewidth=1.8, marker=marker, markevery=5,
                markersize=3.5, label=label, zorder=3)
        ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0)

    real_real = float(data["real_real_mean"].mean())
    real_real_sd = float(data["real_real_sd"].mean())
    ax.axhline(real_real, color="#4D5966", linestyle=(0, (4, 2)), linewidth=1.2,
               label=f"Real-Real reference ({real_real:.3f})", zorder=2)
    ax.fill_between(x, real_real - real_real_sd, real_real + real_real_sd,
                    color="#4D5966", alpha=0.08, linewidth=0)
    ax.set_xlabel("Training epoch")
    ax.set_ylabel("MMD distance")
    ax.set_xlim(1, 40)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40])
    ax.set_title("Generated-to-real postoperative feature discrepancy", loc="left", pad=8)
    ax.grid(axis="y", color="#DDE2E7", linewidth=0.7)
    ax.legend(loc="upper right", fontsize=7.3)
    export_figure(fig, output_dir / "mmd_epoch_curve")


def plot_modality_importance(summary_path: Path, output_dir: Path):
    data = pd.read_csv(summary_path)
    required = {"class", "modality", "mean", "sd", "n"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Modality summary is missing columns: {sorted(missing)}")
    data["class"] = pd.Categorical(data["class"], CLASS_ORDER, ordered=True)
    data["modality"] = pd.Categorical(data["modality"], MODALITY_ORDER, ordered=True)
    data = data.sort_values(["class", "modality"])
    if len(data) != len(CLASS_ORDER) * len(MODALITY_ORDER):
        raise ValueError("Modality summary must contain one row per class and modality")

    fig, ax = plt.subplots(figsize=(5.25, 3.55), constrained_layout=True)
    modality_positions = np.arange(len(MODALITY_ORDER))
    width = 0.23
    offsets = np.linspace(-width, width, len(CLASS_ORDER))
    for class_index, class_name in enumerate(CLASS_ORDER):
        subset = data[data["class"] == class_name].set_index("modality").reindex(MODALITY_ORDER)
        means = subset["mean"].to_numpy(dtype=float)
        sds = subset["sd"].to_numpy(dtype=float)
        bars = ax.bar(
            modality_positions + offsets[class_index], means, width,
            yerr=sds, capsize=2.2, linewidth=0.7, edgecolor="white",
            color=CLASS_COLORS[class_name], label=class_name,
            error_kw={"elinewidth": 0.8, "capthick": 0.8},
        )
        for bar, n in zip(bars, subset["n"].to_numpy(dtype=int)):
            bar.set_gid(f"{class_name}, n={n}")

    ax.axhline(1 / 3, color="#59636E", linestyle=(0, (4, 2)), linewidth=1.1,
               label="Uniform weight (1/3)")
    ax.set_xticks(modality_positions, ["CT", "Frozen-section\nWSI", "Generated postoperative\nWSI"])
    ax.set_ylabel("Mean CMAA modality weight")
    peak = float((data["mean"] + data["sd"]).max())
    ax.set_ylim(0, min(1, max(0.6, peak * 1.12)))
    ax.set_title("Modality Importance Weights by Invasiveness Category", loc="left", pad=8)
    ax.grid(axis="y", color="#DDE2E7", linewidth=0.7)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=7.2)
    export_figure(fig, output_dir / "modality_importance_by_category")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--panels", choices=("both", "mmd", "modality"), default="both")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_plot_style()
    if args.panels in ("both", "mmd"):
        plot_mmd(args.data_dir / "mmd_summary.csv", args.output_dir)
    if args.panels in ("both", "modality"):
        plot_modality_importance(args.data_dir / "modality_importance_summary.csv", args.output_dir)


if __name__ == "__main__":
    main()
