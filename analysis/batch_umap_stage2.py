from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm
from umap import UMAP


UMAP_KWARGS = {
    "n_neighbors": 15,
    "min_dist": 0.1,
    "n_components": 2,
    "metric": "euclidean",
    "random_state": 42,
}


def load_feature(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    required = ("x0_real", "x0_gen", "x0_frozen")
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"{path} is missing feature keys: {missing}")

    return tuple(data[key].float().numpy() for key in required)


def plot_feature_file(input_path: Path, output_path: Path) -> None:
    x_real, x_gen, x_frozen = load_feature(input_path)
    features = np.concatenate((x_real, x_gen, x_frozen), axis=0)
    tags = np.concatenate((
        np.repeat("real", len(x_real)),
        np.repeat("gen", len(x_gen)),
        np.repeat("frozen", len(x_frozen)),
    ))

    embedding = UMAP(**UMAP_KWARGS).fit_transform(features)

    fig, ax = plt.subplots(figsize=(8, 7))
    for tag, label, color in (
        ("real", "Real", "tab:blue"),
        ("gen", "Generate", "tab:red"),
        ("frozen", "Frozen", "tab:green"),
    ):
        selected = tags == tag
        ax.scatter(
            embedding[selected, 0],
            embedding[selected, 1],
            s=8,
            alpha=0.6,
            label=label,
            c=color,
        )

    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = parser.parse_args()

    for fold in args.folds:
        feature_dir = args.feature_root / f"fold_{fold}"
        output_dir = args.output_root / f"fold_{fold}_umap"
        files = sorted(feature_dir.glob("epoch_*.pt"))
        if not files:
            raise FileNotFoundError(f"No epoch feature files found in {feature_dir}")

        output_dir.mkdir(parents=True, exist_ok=True)
        for input_path in tqdm(files, desc=f"Fold {fold}"):
            plot_feature_file(input_path, output_dir / f"{input_path.stem}.png")

        print(f"Fold {fold}: saved {len(files)} figures to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
