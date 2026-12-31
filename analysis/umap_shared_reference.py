from __future__ import annotations
# NOTE: This script uses a shared-reference UMAP approach (transform intermediate epochs
# onto a coordinate system fitted from the first and last epochs). This is a supplementary
# visualization and differs from the per-epoch independent fitting used in Fig. 4 of the paper
# (see batch_umap_stage2.py for the Fig. 4 reproduction script).

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm
from umap import UMAP


def load_epoch(path: Path) -> dict[str, object]:
    return torch.load(path, map_location="cpu", weights_only=False)


def as_numpy(data: dict[str, object], key: str) -> np.ndarray:
    return data[key].float().numpy()


def draw_epoch(
    output_path: Path,
    real_xy: np.ndarray,
    generated_xy: np.ndarray,
    frozen_xy: np.ndarray,
    postoperative_limits: tuple[tuple[float, float], tuple[float, float]],
    frozen_limits: tuple[tuple[float, float], tuple[float, float]],
) -> None:
    fig, (post_ax, frozen_ax) = plt.subplots(
        1,
        2,
        figsize=(10, 4.7),
        gridspec_kw={"width_ratios": (2.1, 1)},
    )
    for ax, points, color, label in (
        (post_ax, generated_xy, "#D96855", "Generated postoperative"),
        (post_ax, real_xy, "#3F7FA6", "Real postoperative"),
        (frozen_ax, frozen_xy, "#3A9276", "Frozen-section"),
    ):
        ax.scatter(
            points[:, 0],
            points[:, 1],
            s=13,
            alpha=0.48,
            label=label,
            color=color,
            linewidths=0,
            rasterized=True,
        )

    post_ax.set_xlim(*postoperative_limits[0])
    post_ax.set_ylim(*postoperative_limits[1])
    frozen_ax.set_xlim(*frozen_limits[0])
    frozen_ax.set_ylim(*frozen_limits[1])
    post_ax.set_title("Postoperative features")
    frozen_ax.set_title("Frozen-section features")
    post_ax.legend(frameon=False, loc="best", fontsize=8)
    for ax in (post_ax, frozen_ax):
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.5,
        0.015,
        "Panels show separate zoom windows from the same fold-specific UMAP embedding.",
        ha="center",
        fontsize=7.5,
        color="#59636E",
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.14)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def process_fold(
    feature_root: Path,
    output_root: Path,
    fold: int,
    n_neighbors: int,
    min_dist: float,
    label: str,
) -> None:
    feature_dir = feature_root / f"fold_{fold}"
    files = [feature_dir / f"epoch_{epoch:03d}.pt" for epoch in range(1, 41)]
    missing = [path.name for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Fold {fold} is missing feature files: {missing}")

    epochs = [load_epoch(path) for path in files]
    x_real = as_numpy(epochs[0], "x0_real")
    x_frozen = as_numpy(epochs[0], "x0_frozen")
    generated = [as_numpy(data, "x0_gen") for data in epochs]

    for epoch, data in enumerate(epochs[1:], start=2):
        if data["case_ids"] != epochs[0]["case_ids"]:
            raise ValueError(f"Fold {fold}, epoch {epoch} case order differs")
        if not np.array_equal(as_numpy(data, "x0_real"), x_real):
            raise ValueError(f"Fold {fold}, epoch {epoch} real features differ")
        if not np.array_equal(as_numpy(data, "x0_frozen"), x_frozen):
            raise ValueError(f"Fold {fold}, epoch {epoch} frozen features differ")

    # Fit one map to fixed references and both endpoint generations, then project
    # every intermediate epoch into that same coordinate system.
    reference = np.concatenate((x_real, x_frozen, generated[0], generated[-1]), axis=0)
    reducer = UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        metric="euclidean",
        random_state=42,
    )
    reference_xy = reducer.fit_transform(reference)
    count = len(x_real)
    real_xy = reference_xy[:count]
    frozen_xy = reference_xy[count:2 * count]
    generated_xy = [reference_xy[2 * count:3 * count]]
    generated_xy.extend(reducer.transform(values) for values in generated[1:-1])
    generated_xy.append(reference_xy[3 * count:])

    postoperative_xy = np.concatenate((real_xy, *generated_xy), axis=0)

    def padded_limits(points: np.ndarray):
        lower = points.min(axis=0)
        upper = points.max(axis=0)
        padding = np.maximum((upper - lower) * 0.06, 0.5)
        return (
            (float(lower[0] - padding[0]), float(upper[0] + padding[0])),
            (float(lower[1] - padding[1]), float(upper[1] + padding[1])),
        )

    postoperative_limits = padded_limits(postoperative_xy)
    frozen_limits = padded_limits(frozen_xy)

    output_dir = output_root / f"fold_{fold}_umap_{label}"
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(tqdm(files, desc=f"Fold {fold}")):
        draw_epoch(
            output_dir / f"{path.stem}.png",
            real_xy,
            generated_xy[index],
            frozen_xy,
            postoperative_limits,
            frozen_limits,
        )

    print(f"Fold {fold}: saved 40 shared-coordinate figures to {output_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--min-dist", type=float, default=0.1)
    parser.add_argument("--label", default="shared_focus")
    args = parser.parse_args()

    for fold in args.folds:
        process_fold(
            args.feature_root,
            args.output_root,
            fold,
            args.n_neighbors,
            args.min_dist,
            args.label,
        )


if __name__ == "__main__":
    main()
