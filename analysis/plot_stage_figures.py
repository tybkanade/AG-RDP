from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment = None


CLASS_ORDER = ["AAH/AIS", "MIA", "IAC"]
MODALITY_ORDER = ["CT", "Frozen-section WSI", "Generated postoperative WSI"]
CLASS_COLORS = {"AAH/AIS": "#4C9BD6", "MIA": "#E9685B", "IAC": "#4BCB83"}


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
    if require_matplotlib_panel_alignment is not None:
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


def plot_mmd(summary_path: Path, output_dir: Path, fullfeature_summary_path: Path | None = None):
    data = pd.read_csv(summary_path)
    required = {
        "epoch", "generated_full_feature_mean", "generated_full_feature_sd", "anchor_mean", "anchor_sd",
        "real_real_mean", "real_real_sd",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"MMD summary is missing columns: {sorted(missing)}")

    data = data.sort_values("epoch")
    if data["epoch"].tolist() != list(range(1, 41)):
        raise ValueError("MMD summary must contain epochs 1 through 40 exactly once")

    fig, ax = plt.subplots(figsize=(6.4, 3.35), constrained_layout=True)
    x = data["epoch"].to_numpy()
    series = [
        ("Anchor-guided residual generation", "generated_full_feature_mean", "generated_full_feature_sd", "#3CA96E", "^", "-."),
        ("Anchor", "anchor_mean", "anchor_sd", "#E04040", "s", "-"),
    ]
    # Optional full-feature comparison curve (from --residual none run)
    if fullfeature_summary_path is not None:
        ff = pd.read_csv(fullfeature_summary_path).sort_values("epoch")
        ax.plot(ff["epoch"].to_numpy(), ff["generated_full_feature_mean"].to_numpy(),
                color="#F0A500", linewidth=1.8, marker="o", markevery=5,
                markersize=3.5, linestyle="--", label="Full-feature generation", zorder=3)
        ax.fill_between(ff["epoch"].to_numpy(),
                        ff["generated_full_feature_mean"] - ff["generated_full_feature_sd"],
                        ff["generated_full_feature_mean"] + ff["generated_full_feature_sd"],
                        color="#F0A500", alpha=0.15, linewidth=0)

    for label, mean_col, sd_col, color, marker, ls in series:
        mean = data[mean_col].to_numpy()
        sd = data[sd_col].to_numpy()
        ax.plot(x, mean, color=color, linewidth=1.8, marker=marker, markevery=5,
                markersize=3.5, linestyle=ls, label=label, zorder=3)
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
    ax.set_title("MMD to real postoperative pathology features", loc="left", pad=8)
    ax.grid(axis="y", color="#DDE2E7", linewidth=0.7)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7.3)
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

    fig, ax = plt.subplots(figsize=(6.4, 4.55))
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.12, right=0.97)
    modality_positions = np.arange(len(MODALITY_ORDER))
    width = 0.25
    offsets = np.array([-width, 0.0, width])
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

    ax.axhline(1 / 3, color="#59636E", linestyle=(0, (4, 2)), linewidth=1.0,
               label="Uniform weight (1/3)")
    ax.set_xticks(modality_positions, ["CT", "FS", "Generated\nPathology"])
    ax.set_ylabel("Mean Fusion Weight")
    peak = float((data["mean"] + data["sd"]).max())
    ax.set_ylim(0, max(0.55, peak * 1.08))
    fig.suptitle("Learned Modality Fusion Weights", y=1.02,
                 fontweight="bold", fontsize=10)
    ax.grid(axis="y", color="#DDE2E7", linestyle="--", linewidth=0.7)
    handles, labels = ax.get_legend_handles_labels()
    uniform_index = labels.index("Uniform weight (1/3)")
    order = [uniform_index] + [i for i in range(len(labels)) if i != uniform_index]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="upper left", bbox_to_anchor=(0.015, 0.96), fontsize=7.2,
              frameon=True, framealpha=0.88, borderpad=0.35, handlelength=1.4,
              borderaxespad=0.0)
    export_figure(fig, output_dir / "modality_importance_by_category")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--panels", choices=("both", "mmd", "modality"), default="both")
    parser.add_argument("--fullfeature-summary", type=Path, default=None,
                        help="Optional mmd_summary.csv from a full-feature (--residual none) run; "
                             "adds a third curve to the MMD figure.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_plot_style()
    if args.panels in ("both", "mmd"):
        plot_mmd(args.data_dir / "mmd_summary.csv", args.output_dir,
                 fullfeature_summary_path=args.fullfeature_summary)
    if args.panels in ("both", "modality"):
        plot_modality_importance(args.data_dir / "modality_importance_summary.csv", args.output_dir)


if __name__ == "__main__":
    main()
