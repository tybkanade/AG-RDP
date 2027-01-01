from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


CLASS_NAMES = ["AAH/AIS", "MIA", "IAC"]
MODALITY_NAMES = ["CT", "Frozen-section WSI", "Generated postoperative WSI"]


def rbf_kernel(x: torch.Tensor, y: torch.Tensor, sigma: float) -> torch.Tensor:
    distances_sq = torch.cdist(x.float(), y.float(), p=2).square()
    return torch.exp(-distances_sq / (2.0 * sigma * sigma))


def mmd_distance(x: torch.Tensor, y: torch.Tensor, sigma: float) -> float:
    k_xx = rbf_kernel(x, x, sigma).mean()
    k_yy = rbf_kernel(y, y, sigma).mean()
    k_xy = rbf_kernel(x, y, sigma).mean()
    mmd_sq = (k_xx + k_yy - 2.0 * k_xy).clamp_min(0.0)
    return float(mmd_sq.sqrt())


def fold_median_bandwidth(real: torch.Tensor) -> float:
    distances = torch.pdist(real.float(), p=2)
    sigma = float(distances.median())
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Could not determine a positive MMD kernel bandwidth")
    return sigma


def real_real_reference(real: torch.Tensor, sigma: float, seed: int, repeats: int = 100) -> float:
    generator = torch.Generator().manual_seed(seed)
    count = len(real)
    split_size = count // 2
    values = []
    for _ in range(repeats):
        order = torch.randperm(count, generator=generator)
        values.append(mmd_distance(real[order[:split_size]], real[order[split_size:]], sigma))
    return float(np.mean(values))


def read_pt(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def collect_mmd(feature_root: Path, modality_root: Path, output_root: Path):
    fold_rows = []
    bandwidths = {}
    sample_counts = {}

    for fold in range(1, 6):
        feature_fold = feature_root / f"fold_{fold}"
        epoch_files = sorted(feature_fold.glob("epoch_*.pt"))
        expected_epochs = [feature_fold / f"epoch_{epoch:03d}.pt" for epoch in range(1, 41)]
        if epoch_files != expected_epochs:
            raise FileNotFoundError(f"Fold {fold} must have one feature file for every epoch 1-40")

        first = read_pt(epoch_files[0])
        real = first["x0_real"].float()
        case_ids = first["case_ids"]
        labels = first["y"].long()

        # Per-epoch anchor features: exported by trainers/anchor.py --feature_export_dir
        # Falls back to fixed final anchor only when anchor_epoch_dir does not exist at all.
        # Partial presence (some epoch files missing) raises an error rather than silently using fixed anchor.
        anchor_epoch_dir = feature_fold.parent.parent / "anchor_feature_export" / f"fold_{fold}"
        if anchor_epoch_dir.exists():
            missing = [ep for ep in range(1, 41) if not (anchor_epoch_dir / f"epoch_{ep:03d}.pt").exists()]
            if missing:
                raise FileNotFoundError(
                    f"anchor_feature_export/fold_{fold} exists but is missing epoch files: {missing}. "
                    f"Re-run anchor training with --feature_export_dir or remove the directory to use fixed anchor."
                )
            has_per_epoch_anchor = True
        else:
            has_per_epoch_anchor = False

        if not has_per_epoch_anchor:
            # fixed anchor from Stage-3 importance export (z_anchor is constant across epochs)
            anchor_export = read_pt(modality_root / f"fold_{fold}.pt")
            if anchor_export["case_ids"] != case_ids or not torch.equal(anchor_export["y"], labels.argmax(dim=-1)):
                raise ValueError(f"Anchor export does not match the held-out cases in fold {fold}")
            fixed_anchor = anchor_export["z_anchor"].float()
            if fixed_anchor.shape != real.shape:
                raise ValueError(f"Anchor and real features have mismatched shapes in fold {fold}")

        sigma = fold_median_bandwidth(real)
        rr = real_real_reference(real, sigma, seed=4200 + fold)
        bandwidths[fold] = sigma
        sample_counts[fold] = len(real)

        for epoch, path in enumerate(epoch_files, start=1):
            current = read_pt(path)
            if current["case_ids"] != case_ids or not torch.equal(current["y"], labels):
                raise ValueError(f"Fold {fold}, epoch {epoch} case order or labels changed")
            if not torch.allclose(current["x0_real"].float(), real, rtol=1e-5, atol=1e-6):
                raise ValueError(f"Fold {fold}, epoch {epoch} real targets differ from epoch 1")

            if has_per_epoch_anchor:
                anchor_ep = read_pt(anchor_epoch_dir / f"epoch_{epoch:03d}.pt")["z_anchor"].float()
            else:
                anchor_ep = fixed_anchor
            fold_rows.append({
                "fold": fold,
                "epoch": epoch,
                "generated_full_feature_mmd": mmd_distance(current["x0_gen"], real, sigma),
                "anchor_mmd": mmd_distance(anchor_ep, real, sigma),
                "real_real_mmd": rr,
                "n_test": len(real),
                "rbf_sigma": sigma,
            })

    by_fold = pd.DataFrame(fold_rows)
    by_fold.to_csv(output_root / "mmd_by_fold_epoch.csv", index=False)
    summary = by_fold.groupby("epoch", as_index=False).agg(
        generated_full_feature_mean=("generated_full_feature_mmd", "mean"),
        generated_full_feature_sd=("generated_full_feature_mmd", "std"),
        anchor_mean=("anchor_mmd", "mean"),
        anchor_sd=("anchor_mmd", "std"),
        real_real_mean=("real_real_mmd", "mean"),
        real_real_sd=("real_real_mmd", "std"),
    )
    summary.to_csv(output_root / "mmd_summary.csv", index=False)
    (output_root / "mmd_metadata.json").write_text(json.dumps({
        "kernel": "Gaussian RBF",
        "estimator": "square root of biased empirical MMD-squared",
        "bandwidth": "per-fold median pairwise Euclidean distance among held-out real postoperative features, fixed across epochs",
        "real_real_reference": "mean over 100 seeded random near-equal splits of each fold's held-out real postoperative features",
        "folds": list(range(1, 6)),
        "test_cases_per_fold": sample_counts,
        "rbf_sigma_by_fold": bandwidths,
    }, indent=2))


def collect_modality_weights(modality_root: Path, output_root: Path):
    rows = []
    for fold in range(1, 6):
        payload = read_pt(modality_root / f"fold_{fold}.pt")
        weights = payload["modality_weights"].float().numpy()
        labels = payload["y"].long().numpy()
        case_ids = payload["case_ids"]
        if weights.shape != (len(labels), 3) or len(case_ids) != len(labels):
            raise ValueError(f"Invalid modality weight dimensions in fold {fold}")
        if not np.allclose(weights.sum(axis=1), 1.0, atol=1e-4):
            raise ValueError(f"Modality weights do not sum to one in fold {fold}")
        for case_id, label, row in zip(case_ids, labels, weights):
            for modality, weight in zip(MODALITY_NAMES, row):
                rows.append({
                    "case_id": case_id,
                    "fold": fold,
                    "class": CLASS_NAMES[int(label)],
                    "modality": modality,
                    "weight": float(weight),
                })

    per_case = pd.DataFrame(rows)
    per_case.to_csv(output_root / "modality_case_weights.csv", index=False)
    summary = per_case.groupby(["class", "modality"], sort=False).agg(
        mean=("weight", "mean"),
        sd=("weight", "std"),
        n=("case_id", "nunique"),
    ).reset_index()
    summary.to_csv(output_root / "modality_importance_summary.csv", index=False)
    per_case.groupby("class", sort=False)["case_id"].nunique().rename("n_cases").to_csv(
        output_root / "modality_class_counts.csv"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--modality-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--panels", choices=("both", "mmd", "modality"), default="both")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.panels in ("both", "mmd"):
        collect_mmd(args.feature_root, args.modality_root, args.output_dir)
    if args.panels in ("both", "modality"):
        collect_modality_weights(args.modality_root, args.output_dir)


if __name__ == "__main__":
    main()
