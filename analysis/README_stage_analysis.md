# Stage Analysis Figures

The bundle produces two figures from the AG-RDP Stage-3 run (internal accuracy 81.36%) and the matching
five-fold Stage-2 configuration.

## MMD figure

`mmd_epoch_curve` compares each held-out fold's anchor-guided generated full
postoperative representation (`x0_gen = z_anchor + r_hat`) with its real
postoperative representation for epochs 1-40. It also shows the fold-specific
frozen Anchor representation and a Real-Real finite-sample reference. The
Anchor is fixed during Stage-2, so its MMD is a horizontal baseline. A separate
no-Anchor full-feature generation run was not exported, so this figure does not
yet reproduce the paper's three-trajectory comparison. A Gaussian RBF kernel is used with a bandwidth fixed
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

Run `plot_stage_figures.py --data-dir <this-directory> --output-dir <plots>`
after the source CSV files have been generated.
