"""
Synthetic-data demo for compute_stage_metrics.py and umap_per_epoch.py.

Creates a minimal fake feature export (5 folds, 40 epochs, 20 patients each)
so the analysis scripts can be exercised without any private clinical data.

Usage:
    python analysis/demo_synthetic.py --out tmp_demo
    python analysis/compute_stage_metrics.py \
        --feature-root tmp_demo/stage2_features \
        --modality-root tmp_demo/importance_eval_final/weights \
        --output-dir tmp_demo/out
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
import torch

N_FOLDS   = 5
N_PATIENTS = 20
N_EPOCHS  = 40
DIM       = 768
CLASSES   = [0] * 7 + [1] * 7 + [2] * 6   # pre-invasive, MIA, IAC


def make_epoch_file(x0_real: torch.Tensor, rng, fold: int, epoch: int, out: pathlib.Path):
    out.mkdir(parents=True, exist_ok=True)
    n = N_PATIENTS
    noise_scale = 1.0 - 0.015 * epoch
    x0_gen = x0_real + torch.from_numpy(
        (rng.standard_normal((n, DIM)) * noise_scale).astype("float32")
    )
    # x0_frozen: frozen-section WSI features (required by umap_per_epoch.py)
    x0_frozen = torch.from_numpy(rng.standard_normal((n, DIM)).astype("float32"))
    # y: correct one-hot encoding — shape (N, num_classes)
    y_idx = torch.tensor(CLASSES, dtype=torch.long)
    y_onehot = torch.zeros(n, 3).scatter_(1, y_idx.unsqueeze(1), 1.0)
    payload = {
        "x0_real":   x0_real,
        "x0_gen":    x0_gen,
        "x0_frozen": x0_frozen,
        "y":         y_onehot,
        "case_ids":  [f"fold{fold}_pt{i:03d}" for i in range(n)],
    }
    torch.save(payload, out / f"epoch_{epoch:03d}.pt")


def make_anchor_file(rng, fold: int, out: pathlib.Path):
    out.mkdir(parents=True, exist_ok=True)
    n = N_PATIENTS
    rng2 = np.random.default_rng(fold * 100)
    z_anchor = torch.from_numpy(rng2.standard_normal((n, DIM)).astype("float32"))
    x0_real  = torch.from_numpy(rng.standard_normal((n, DIM)).astype("float32"))
    # modality_weights: N×3, each row sums to 1 (simulated CMAA fusion weights)
    raw = torch.from_numpy(rng2.uniform(0.2, 0.6, (n, 3)).astype("float32"))
    modality_weights = raw / raw.sum(dim=1, keepdim=True)
    payload = {
        "z_anchor": z_anchor,
        "x0_real":  x0_real,
        "modality_weights": modality_weights,
        "case_ids": [f"fold{fold}_pt{i:03d}" for i in range(n)],
        "y": torch.tensor(CLASSES, dtype=torch.long),
    }
    torch.save(payload, out / f"fold_{fold}.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="tmp_demo",
                        help="Output root directory (default: tmp_demo)")
    args = parser.parse_args()
    root = pathlib.Path(args.out)

    rng = np.random.default_rng(42)
    for fold in range(1, N_FOLDS + 1):
        feature_fold = root / "stage2_features" / f"fold_{fold}"
        # Generate fixed x0_real for this fold (same across all epochs)
        fold_rng = np.random.default_rng(fold * 1000)
        x0_real = torch.from_numpy(fold_rng.standard_normal((N_PATIENTS, DIM)).astype("float32"))
        for epoch in range(1, N_EPOCHS + 1):
            make_epoch_file(x0_real, rng, fold, epoch, feature_fold)
        anchor_out = root / "importance_eval_final" / "weights"
        make_anchor_file(rng, fold, anchor_out)

    print(f"Synthetic demo data written to: {root.resolve()}")
    print("Run analysis with:")
    print(f"  python analysis/compute_stage_metrics.py \\")
    print(f"      --feature-root {root}/stage2_features \\")
    print(f"      --modality-root {root}/importance_eval_final/weights \\")
    print(f"      --output-dir {root}/out")


if __name__ == "__main__":
    main()
