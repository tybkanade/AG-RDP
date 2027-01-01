# Stage Analysis Figures

The bundle produces two figures from the AG-RDP Stage-3 run (internal accuracy 81.36%) and the matching
five-fold Stage-2 configuration.

## MMD figure

`mmd_epoch_curve` compares each held-out fold's anchor-guided generated full
postoperative representation (`x0_gen = z_anchor + r_hat`) with its real
postoperative representation for epochs 1-40. It also shows the fold-specific
frozen Anchor representation and a Real-Real finite-sample reference. A Gaussian RBF kernel is used with a bandwidth fixed
per fold to the median pairwise Euclidean distance among that fold's held-out
real representations. The reported distance is the square root of the biased
empirical MMD-squared estimator. Real-Real reference values average 100 seeded
random near-equal splits of the held-out real representations. The shaded bands
show between-fold standard deviation.

The new Stage-2 trajectory reuses the selected Stage-1, Anchor, teacher, PAM,
training split, and hyperparameters from the AG-RDP run. Since the epoch-wise
diffusion checkpoints from the historical run were not retained, the saved
epoch features come from this matching-config rerun and are not claimed to be
bit-identical to the historical training trajectory.

**Note on random-state isolation:** enabling `--feature_export_dir` causes one
additional test-fold diffusion sampling call per epoch, which consumes extra
random-number draws and shifts the subsequent training batch order relative to
a run without export. The Fig. 7 curves were produced from a dedicated
reproduction run with the same configuration and are therefore not
sample-for-sample identical to the original training trajectory.

## Modality importance figure

For each fold, the historical best Stage-3 checkpoint is evaluated on its
held-out fold. The figure reports mean and standard deviation across held-out
cases for CT, frozen-section WSI, and generated postoperative WSI CMAA weights.
The weights are relative fusion weights and should not be interpreted as causal
feature importance. Fold-level modality vectors sum to one per case. `n` is the
number of held-out cases in each category pooled across folds.

## Source data

- `mmd_by_fold_epoch.csv`: one row per fold and epoch
- `mmd_summary.csv`: mean and standard deviation by epoch for plotting
- `modality_case_weights.csv`: one row per held-out case and modality
- `modality_importance_summary.csv`: class-wise means, SDs, and sample counts
- `modality_class_counts.csv`: unique held-out case counts by class
- `mmd_metadata.json`: kernel, bandwidth, reference-split, and sample details
- `importance_eval_final/weights/fold_*.pt`: case-level CMAA modality weights
- `umap_feature_export/features/fold_*/epoch_*.pt`: real, generated,
  and frozen-section features for each held-out case and training epoch

## Reproducing Fig. 7 (three MMD trajectories)

Fig. 7 shows three curves: Residual generation, Full-feature generation, and Anchor.

**Residual generation** (the main AG-RDP Stage-2 run):
```bash
python train.py stage2 --log_dir log/stage2 \
    --residual intra \
    --anchor_ckpt 'log/anchor/fold_{fold_id}/anchor.pth' \
    --feature_export_dir <path>/stage2_features
```

**Full-feature generation** (run Stage-2 with `--residual none` — CPD generates the full postop representation directly without an Anchor):
```bash
python train.py stage2 --log_dir log/stage2_fullfeature \
    --feature_export_dir <path>/stage2_fullfeature_features \
    --residual none
```
No `--anchor_ckpt` needed.

**Anchor curve** (per-epoch anchor predictor output):
```bash
python train.py anchor --log_dir log/anchor \
    --feature_export_dir <path>/anchor_feature_export
```

Then compute MMD:
```bash
python analysis/compute_stage_metrics.py \
    --feature-root <path>/stage2_features \
    --modality-root <path>/importance_eval_final/weights \
    --output-dir <path>/out
```

To plot the three-curve MMD figure (residual + full-feature + anchor), also compute
the full-feature run's summary and pass it to the plotting script:

```bash
python train.py stage2 --log_dir log/stage2_fullfeature \
    --residual none \
    --feature_export_dir <path>/stage2_fullfeature_features

python analysis/compute_stage_metrics.py \
    --feature-root <path>/stage2_fullfeature_features \
    --modality-root <path>/importance_eval_final/weights \
    --output-dir <path>/fullfeature_out

python analysis/plot_stage_figures.py \
    --data-dir <path>/out \
    --fullfeature-summary <path>/fullfeature_out/mmd_summary.csv \
    --output-dir <path>/plots
```

## Minimal synthetic-data demo (no clinical data required)

```bash
python analysis/demo_synthetic.py --out tmp_demo
python analysis/compute_stage_metrics.py \
    --feature-root tmp_demo/stage2_features \
    --modality-root tmp_demo/importance_eval_final/weights \
    --output-dir tmp_demo/out
```
This generates 5 folds × 40 epochs of random 768-dimensional features and runs the full metrics pipeline end-to-end.

