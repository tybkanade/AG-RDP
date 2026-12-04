# -*- coding: utf-8 -*-
"""
Stage-3：最终融合分类（CMAA）。

    Stage-A（Stage-1 权重，冻结）       -> CT 特征 / 冰冻 WSI 特征 [B,m]，以及 condition_vector
    Anchor + 扩散模型（Stage-2，冻结）  -> 伪术后病理特征 x0_gen = z_anchor + r̂ [B,m]
    CMAA.fusion([CT, 冰冻 WSI, x0_gen]) -> logits（CMAA 可由 --fusion_ckpt 初始化）

只训练 CMAA 和可选的生成残差门控；推理时不需要真实术后病理，术后特征由扩散模型采样生成。

    python train.py stage3 --stage2_ckpt <stage2_run> --stage1_ckpt <stage1_run> ...
"""
from copy import copy
import json
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm

from config.configs import DiffusionConfig
from config.paths import EXCEL, INTRA_WSI_DIR, AGG_PRETRAINED, X0_STATS_ROOT, STAGE1_MASK_FILE, STAGE2_RUN
from models.integrated_model import generated_fusion_mask
from trainers.stage2 import build_model, masked_inputs
from utils.pipeline import (
    N_CLASSES, BestTracker, LoadedFixedMaskManager, sample_keys, autocast_ctx, best_stats, build_bimodal_dataset,
    add_fusion_args, build_param_groups, fusion_arch, stage_a_arch,
    build_warmup_cosine, iter_folds, load_diff_from_stage2_ckpt, load_stage_a_from_stage1_ckpt,
    load_titanagg_from_ckpt, make_collate_fn, make_loaders, print_epoch, random_modality_drop, resolve_fold_ckpt,
    save_kfold_summary, trainable_params,
)
from utils.utils import (
    _maybe_save_topk, compute_epoch_metrics_macro, ensure_finite, freeze_module,
    sanitize_logits_for_metrics, save_epoch_metrics, set_seed, update_epoch_buffers,
)

criterion = None


class Stage3ClassificationLoss(nn.Module):
    def __init__(self, loss_type="focal", focal_gamma=2.0, focal_mix_weight=0.5,
                 class_weights=None, label_smoothing=0.0):
        super().__init__()
        self.loss_type = loss_type
        self.focal_gamma = focal_gamma
        self.focal_mix_weight = focal_mix_weight
        self.label_smoothing = label_smoothing
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits, targets):
        if targets.ndim == 2:
            targets = targets.argmax(dim=-1)
        ce = F.cross_entropy(
            logits, targets, reduction="none", label_smoothing=self.label_smoothing
        )
        sample_weights = None
        if self.class_weights is not None:
            sample_weights = self.class_weights[targets]
        ce_loss = (ce * sample_weights).mean() if sample_weights is not None else ce.mean()
        if self.loss_type == "cross_entropy":
            return ce_loss

        focal = ((1 - torch.exp(-ce)) ** self.focal_gamma) * ce
        if sample_weights is not None:
            focal = focal * sample_weights
        focal_loss = focal.mean()
        if self.loss_type == "focal":
            return focal_loss
        return self.focal_mix_weight * focal_loss + (1 - self.focal_mix_weight) * ce_loss


class GeneratedResidualGate(nn.Module):
    """Predict a per-case residual strength from the frozen multimodal features."""

    def __init__(self, feature_dim: int, hidden_dim: int = 128, initial_strength: float = 0.9):
        super().__init__()
        self.enabled = True
        self.network = nn.Sequential(
            nn.Linear(feature_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        initial_logit = torch.logit(torch.tensor(initial_strength))
        nn.init.constant_(self.network[-1].bias, float(initial_logit))

    def forward(self, ct_feat, intra_feat, anchor_feat, generated_feat):
        if not self.enabled:
            return generated_feat
        residual = generated_feat - anchor_feat
        gate_input = torch.cat((ct_feat, intra_feat, anchor_feat, residual), dim=-1)
        strength = torch.sigmoid(self.network(gate_input.float()))
        return anchor_feat + strength * residual


class AblationClassifier(nn.Module):
    """Small classifier used when a fusion module is intentionally removed."""
    def __init__(self, feature_dim: int, num_classes: int = N_CLASSES):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, num_classes))

    def forward(self, x):
        return self.net(x.float())


def stage2_ddim_steps(stage2_ckpt: Optional[str]) -> int:
    """Stage-2 checkpoint 中记录的 train_ddim_steps（采样步数须与 Stage-2 训练一致）。"""
    if not stage2_ckpt or not os.path.isfile(stage2_ckpt):
        return DiffusionConfig.train_ddim_steps
    ckpt = torch.load(stage2_ckpt, map_location="cpu", weights_only=False)
    return int(ckpt.get("train_ddim_steps", DiffusionConfig.train_ddim_steps))


def set_stage3_train_mode(model: nn.Module):
    """只训练 Stage-3 融合模块与启用的生成残差门控。"""
    model.train()
    model.stage_a.eval()
    model.diff.eval()
    model.TitanAgg.eval()
    model.gen_classifier.eval()
    model.cmaa.train()
    if model.anchor is not None:
        model.anchor.eval()


def load_fusion_from_ckpt(model, ckpt_path: Optional[str], device="cuda"):
    """加载已训练的 CMAA 权重（CMAA checkpoint 或完整模型的 cmaa.*）。"""
    if ckpt_path is None:
        return
    if not os.path.isfile(ckpt_path):
        print(f"[Fusion] checkpoint not found, skip: {ckpt_path}")
        return

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    target_state = model.cmaa.state_dict()
    load_state, skipped = {}, 0

    for k, v in state_dict.items():
        for prefix in ("cmaa.", "module.cmaa."):
            if k.startswith(prefix):
                k = k[len(prefix):]
                break
        if k.removeprefix("module.").startswith(("TableEncoder.", "proj_tab.", "head_tab.")):
            raise ValueError(f"Fusion checkpoint uses the old tabular modality: {ckpt_path}")
        if k in target_state and target_state[k].shape == v.shape:
            load_state[k] = v
        else:
            skipped += 1

    missing, unexpected = model.cmaa.load_state_dict(load_state, strict=False)
    print(f"[Fusion Load] matched={len(load_state)}, skipped={skipped}, missing={len(missing)}, "
          f"unexpected={len(unexpected)}")
    # 融合部分必须全部加载
    core = [k for k in missing
            if k.split(".")[0] in ("cmt", "modal_fusion", "proj_ct", "proj_post", "proj_intra", "head_fuse")]
    if core:
        raise RuntimeError(f"[Fusion Load] {len(core)} 个融合参数未加载（如 {core[0]}）：CMAA 结构与 fusion_ckpt 不一致？")


@torch.no_grad()
def build_stage3_features(model, CT, WSI_intra_feat, modality_mask, sample_steps: int,
                          n_samples: int = 1, ablation_mode: str = "full"):
    """
    Stage-A + 扩散采样（不求梯度）。
    返回 CT_feat, WSI_feat, [x0_gen × n_samples]（均 [B,m]）与三模态 mask [B,3]
    Anchor 基底、生成特征列表与三模态 mask（顺序 [CT, WSI_intra, x0_gen]）。
    Stage-A 只算一次，扩散模型以同一 condition 独立采样 n_samples 次。
    """
    stage_a_out = model._forward_first(CT=CT, WSI_intra_feat=WSI_intra_feat, modality_mask=modality_mask)
    if ablation_mode == "anchor_only":
        if model.anchor is None:
            raise RuntimeError("anchor_only requires an Anchor-enabled Stage-2 checkpoint")
        anchor = model._anchor_base(stage_a_out)
        x0_out = [anchor] * n_samples if n_samples > 1 else anchor
    else:
        x0_out = model.sample_post(stage_a_out, sample_steps, n_samples=n_samples)
    x0_gen = [x0_out] if isinstance(x0_out, torch.Tensor) else x0_out
    fusion_mask = generated_fusion_mask(stage_a_out["modality_mask"])
    anchor_feat = model._anchor_base(stage_a_out)
    if anchor_feat is None:
        anchor_feat = torch.zeros_like(x0_gen[0])
    return (stage_a_out["CT_feature_flat"], stage_a_out["WSI_feature_flat"],
            anchor_feat, x0_gen, fusion_mask)


def run_epoch_stage3(model, loader, mask_manager, device, epoch, log_dir, sample_steps, optimizer=None,
                     n_val_samples=1, split=None, modality_dropout=0.0, ablation_mode="full",
                     ablation_classifier=None, importance_export_path=None, sample_ids=None):
    """
    optimizer 为 None 时为验证。Stage-A / 扩散冻结，no_grad 采样 x0_gen 后训练 CMAA。
    验证时 x0_gen 采样 n_val_samples 次，对融合后的 softmax 概率取平均；不使用真实术后 WSI。
    返回的 loss 为按 batch 数平均。
    """
    train = optimizer is not None
    split = split or ("train" if train else "val")
    if train:
        set_stage3_train_mode(model)
        params = trainable_params(optimizer)
    else:
        model.eval()

    total_loss = 0.0
    buf = {"y_true": [], "y_pred": [], "proba": []}
    importance = {"weights": [], "z_anchor": [], "labels": [], "case_ids": []}
    ac_ctx = autocast_ctx(device)

    with torch.set_grad_enabled(train):
        for batch in tqdm(loader, desc=f"{split.capitalize()} Stage3 Ep{epoch}"):
            CT_in, intra_in, modality_mask = masked_inputs(batch, mask_manager, device)
            y_1h = batch["y"].to(device, non_blocking=True)
            y_idx = y_1h.argmax(dim=-1)

            if train:
                optimizer.zero_grad(set_to_none=True)

            n = 1 if train else max(1, n_val_samples)
            CT_feat, WSI_feat, anchor_feat, x0_gens, fusion_mask = build_stage3_features(
                model, CT_in, intra_in, modality_mask, sample_steps, n_samples=n,
                ablation_mode=ablation_mode)
            x0_gens = [
                model.generated_residual_gate(CT_feat, WSI_feat, anchor_feat, x0_gen)
                for x0_gen in x0_gens
            ]
            if train and modality_dropout > 0:
                fusion_mask = random_modality_drop(fusion_mask, modality_dropout)
            batch_importance = None
            with ac_ctx:
                if ablation_mode in ("direct_generated", "direct_anchor"):
                    source = x0_gens[0] if ablation_mode == "direct_generated" else anchor_feat
                    logits = ablation_classifier(source)
                elif n == 1:
                    fusion_out = model.cmaa.fusion(CT_feat, WSI_feat, x0_gens[0],
                                                   modality_mask=fusion_mask)
                    logits = fusion_out["logits"]
                    batch_importance = fusion_out["modal_alpha_ct_intra_post"]
                else:
                    fusion_outs = [model.cmaa.fusion(CT_feat, WSI_feat, x0,
                                                     modality_mask=fusion_mask) for x0 in x0_gens]
                    prob = torch.stack([out["logits"].float().softmax(dim=-1)
                                        for out in fusion_outs]).mean(0)
                    logits = prob.clamp_min(1e-8).log()
                    batch_importance = torch.stack([
                        out["modal_alpha_ct_intra_post"] for out in fusion_outs
                    ]).mean(0)
                loss = criterion(logits, y_idx)

            if importance_export_path:
                if batch_importance is None:
                    raise RuntimeError("CMAA returned no modality weights for importance export")
                importance["weights"].append(batch_importance.float().cpu())
                importance["z_anchor"].append(anchor_feat.float().cpu())
                importance["labels"].append(y_idx.cpu())
                indexes = batch["__sample_index__"].tolist()
                importance["case_ids"].extend(sample_ids[index] for index in indexes)

            if train:
                if not ensure_finite("logits", logits) or not ensure_finite("loss", loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                optimizer.step()

            total_loss += float(loss.item())
            update_epoch_buffers(buf, sanitize_logits_for_metrics(logits), y_1h)

    n = max(1, len(loader))
    metrics = compute_epoch_metrics_macro(buf, num_classes=N_CLASSES)
    metrics["loss"] = total_loss / n
    metrics["cls_loss"] = total_loss / n
    save_epoch_metrics(log_dir, split, epoch, metrics)
    if importance_export_path:
        from pathlib import Path
        import os

        target = Path(importance_export_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fold": int(target.stem.split("_")[-1]),
            "modality_names": ["CT", "Frozen-section WSI", "Generated postoperative WSI"],
            "modality_weights": torch.cat(importance["weights"], dim=0),
            "z_anchor": torch.cat(importance["z_anchor"], dim=0),
            "y": torch.cat(importance["labels"], dim=0),
            "case_ids": importance["case_ids"],
        }
        temporary = target.with_suffix(target.suffix + ".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, target)
    return metrics


def add_args(p):
    p.add_argument("--excel", default=EXCEL)
    p.add_argument("--wsi_dir", default=INTRA_WSI_DIR)
    p.add_argument("--log_dir", required=True)
    p.add_argument("--stage2_ckpt", default=STAGE2_RUN,
                   help="Stage-2 checkpoint（扩散模型 + Anchor）：k 折运行根目录（按折取最优）/ 含 {fold_id} 的模板 / 具体文件")
    p.add_argument("--stage1_ckpt", default=None,
                   help="Stage-A 来源的 Stage-1 checkpoint（写法同上）；默认取 Stage-2 checkpoint 中的")
    p.add_argument("--stage1_mask_file", default=STAGE1_MASK_FILE)
    p.add_argument("--agg_ckpt", default=AGG_PRETRAINED)
    p.add_argument("--fusion_ckpt", default=None, help="可选：CMAA 初始化权重（写法同上）")
    p.add_argument("--eval_ckpt", default=None,
                   help="只评估：加载该 Stage-3 checkpoint（写法同上），在评估折上评估一次，不训练")
    p.add_argument("--importance_export_dir", default=None,
                   help="只评估时导出 held-out 病例的 CMAA 模态权重")
    p.add_argument("--x0_stats_root", default=X0_STATS_ROOT,
                   help="扩散 x0 统计（会被 Stage-2 checkpoint 中保存的值覆盖）")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--warmup_epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-5, help="CMAA 融合模块的 lr")
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--val_sample_steps", type=int, default=None,
                   help="DDIM 采样步数；默认取 Stage-2 训练时的 train_ddim_steps")
    p.add_argument("--modality_dropout", type=float, default=0.3,
                   help="训练时每个样本以该概率随机去掉部分模态")
    p.add_argument("--gate_init", type=float, default=0.9,
                   help="生成残差门控的初始强度，范围 (0, 1)")
    p.add_argument("--disable_residual_gate", action="store_true",
                   help="消融对照：直接使用扩散生成的术后特征")
    p.add_argument("--ablation_mode", choices=("full", "no_anchor", "anchor_only",
                   "fusion_concat", "direct_generated", "direct_anchor"), default="full")
    p.add_argument("--loss_type", choices=("focal", "cross_entropy", "mixed"), default="focal")
    p.add_argument("--focal_gamma", type=float, default=2.0)
    p.add_argument("--focal_mix_weight", type=float, default=0.5,
                   help="mixed 模式下 Focal Loss 的权重，CE 权重为 1 - focal_mix_weight")
    p.add_argument("--class_weight_power", type=float, choices=(0.0, 0.5, 1.0), default=0.0,
                   help="按训练折类别频率加权：0 不加权，0.5 逆平方根，1 逆频率")
    p.add_argument("--label_smoothing", type=float, default=0.0)
    add_fusion_args(p)
    p.add_argument("--n_val_samples", type=int, default=5,
                   help="验证 / 测试时 x0_gen 独立采样次数，对融合后的 softmax 概率取平均（1 = 单次采样）")
    p.add_argument("--topk", type=int, default=3)
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--folds", type=int, nargs="*", default=None, help="只跑指定折（1-based），默认全部")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)


def run(args):
    global criterion
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(args.seed if getattr(args, "train_seed", None) is None else args.train_seed)   # --train_seed 只影响训练随机性
    if not 0 <= args.focal_mix_weight <= 1:
        raise ValueError("--focal_mix_weight must be in [0, 1]")
    if args.focal_gamma < 0:
        raise ValueError("--focal_gamma must be non-negative")

    full_ds = build_bimodal_dataset(args.excel, args.wsi_dir)
    mask_manager = LoadedFixedMaskManager(mask_file=args.stage1_mask_file, expected_len=len(full_ds),
                                  expected_keys=sample_keys(full_ds))
    print("[Stage-3] Loaded fixed modality masks from Stage-1:")
    print(json.dumps(mask_manager.summary(), indent=2, ensure_ascii=False))

    collate_fn = make_collate_fn(ct_crop_h=33)
    fold_best_results = []

    for fold_id, train_idx, val_idx, fold_dir, ckpt_dir in iter_folds(full_ds, args.n_folds, args.seed,
                                                                        args.log_dir, args.folds):
        train_loader, val_loader = make_loaders(full_ds, train_idx, val_idx, collate_fn, args.num_workers,
                                                batch_size=args.batch_size)
        class_weights = None
        if args.class_weight_power > 0:
            class_counts = full_ds.y[train_idx].sum(dim=0).float().to(device)
            if (class_counts <= 0).any():
                raise ValueError(f"Fold {fold_id} training split is missing a class")
            frequencies = class_counts / class_counts.sum()
            class_weights = frequencies.pow(-args.class_weight_power)
            class_weights = class_weights / class_weights.mean()
        criterion = Stage3ClassificationLoss(
            loss_type=args.loss_type,
            focal_gamma=args.focal_gamma,
            focal_mix_weight=args.focal_mix_weight,
            class_weights=class_weights,
            label_smoothing=args.label_smoothing,
        ).to(device)
        print(f"[Stage-3 Loss] type={args.loss_type}, gamma={args.focal_gamma}, "
              f"focal_mix={args.focal_mix_weight}, class_weight_power={args.class_weight_power}")
        stage2_ckpt = resolve_fold_ckpt(args.stage2_ckpt, fold_id)
        stage1_ckpt = resolve_fold_ckpt(args.stage1_ckpt, fold_id)

        # 采样步数与 Stage-2 训练时的可微 DDIM 步数保持一致
        steps = args.val_sample_steps or stage2_ddim_steps(stage2_ckpt)
        print(f"[Stage-3] DDIM sample steps = {steps}")

        fold_args = copy(args)
        fold_args.stage_a_arch = stage_a_arch(stage1_ckpt or stage2_ckpt)
        evaluation_path = resolve_fold_ckpt(args.eval_ckpt, fold_id)
        fusion_path = resolve_fold_ckpt(args.fusion_ckpt, fold_id)
        evaluation_ckpt = None
        if evaluation_path:
            evaluation_ckpt = torch.load(evaluation_path, map_location="cpu", weights_only=False)
            vars(fold_args).update(fusion_arch(evaluation_ckpt))
        elif fusion_path and args.ablation_mode != "fusion_concat":
            vars(fold_args).update(fusion_arch(torch.load(fusion_path, map_location="cpu", weights_only=False)))
        if args.ablation_mode == "fusion_concat":
            fold_args.fusion_type = "concat"
        model = build_model(fold_args, fold_id, device)
        if not 0.0 < args.gate_init < 1.0:
            raise ValueError("--gate_init must be between 0 and 1")
        model.generated_residual_gate = GeneratedResidualGate(
            model.cfg.m, initial_strength=args.gate_init
        ).to(device)
        model.generated_residual_gate.enabled = not args.disable_residual_gate
        load_stage_a_from_stage1_ckpt(model, stage1_ckpt or stage2_ckpt, device=device)
        load_diff_from_stage2_ckpt(model, stage2_ckpt, device=device)   # 含扩散 mean/std buffer 与 Anchor
        load_titanagg_from_ckpt(model, resolve_fold_ckpt(args.agg_ckpt, fold_id), device=device)
        if evaluation_ckpt is None and args.ablation_mode != "fusion_concat":
            load_fusion_from_ckpt(model, fusion_path, device=device)
        if args.ablation_mode == "no_anchor":
            model.anchor = None
        if args.ablation_mode in ("direct_generated", "direct_anchor"):
            model.ablation_classifier = AblationClassifier(model.cfg.m, N_CLASSES).to(device)

        if evaluation_ckpt is not None:
            sd = evaluation_ckpt["model"]
            # 训练时的 checkpoint 中扩散网络另有一份别名 key（diff.model_single.* 与 diff.model.* 为同一模块）
            sd = {k: v for k, v in sd.items() if not k.startswith(("diff.model_single.", "diff.model_multi."))}
            missing, unexpected = model.load_state_dict(sd, strict=False)
            unexpected = [key for key in unexpected if not key.startswith("generated_residual_gate.")]
            legacy_gate = any(key.startswith("generated_residual_gate.") for key in missing)
            missing = [key for key in missing if not key.startswith("generated_residual_gate.")]
            if missing or unexpected:
                raise RuntimeError(f"[Stage-3] checkpoint mismatch: missing={missing[:3]}, "
                                   f"unexpected={unexpected[:3]}")
            if legacy_gate or not evaluation_ckpt.get("residual_gate_enabled", True):
                model.generated_residual_gate.enabled = False
                print("[Stage-3] legacy checkpoint detected; residual gate disabled")
            print(f"[Stage-3] eval only: {evaluation_path}")
            set_seed(args.seed)
            importance_path = (os.path.join(args.importance_export_dir, f"fold_{fold_id}.pt")
                               if args.importance_export_dir else None)
            te = run_epoch_stage3(model, val_loader, mask_manager, device, 0, fold_dir, sample_steps=steps,
                                  n_val_samples=args.n_val_samples, split="eval",
                                  importance_export_path=importance_path,
                                  sample_ids=sample_keys(full_ds))
            print(f"[Fold {fold_id}] Test Acc = {te['acc']:.4f}")
            fold_best_results.append(best_stats(te))
            continue

        freeze_module(model.TitanAgg)
        freeze_module(model.gen_classifier)
        ablation_head = getattr(model, "ablation_classifier", None)
        optimizer = optim.AdamW(build_param_groups([
            ("cmaa", model.cmaa, args.lr),
            ("generated_residual_gate", model.generated_residual_gate,
             0.0 if args.disable_residual_gate else args.lr),
            ("ablation_classifier", ablation_head, args.lr) if ablation_head is not None else
            ("ablation_classifier", nn.Identity(), 0.0),
            ("stage_a", model.stage_a, 0.0),
            ("diff", model.diff, 0.0),
        ], args.weight_decay))
        scheduler = build_warmup_cosine(optimizer, args.epochs, args.warmup_epochs)
        best = BestTracker()
        topk_ckpts = []

        for epoch in range(1, args.epochs + 1):
            print(f"\n========== Epoch {epoch}/{args.epochs} ==========")
            train_stats = run_epoch_stage3(model, train_loader, mask_manager, device, epoch, fold_dir,
                                           sample_steps=steps, optimizer=optimizer,
                                           modality_dropout=args.modality_dropout,
                                           ablation_mode=args.ablation_mode,
                                           ablation_classifier=ablation_head)
            val_stats = run_epoch_stage3(model, val_loader, mask_manager, device, epoch, fold_dir,
                                         sample_steps=steps, n_val_samples=args.n_val_samples,
                                         ablation_mode=args.ablation_mode,
                                         ablation_classifier=ablation_head)
            scheduler.step()
            print_epoch(epoch, train_stats, val_stats)
            best.update(val_stats)

            ckpt_payload = {"epoch": epoch, "val_acc": float(val_stats["acc"]), "model": model.state_dict(),
                            "stage1_ckpt": stage1_ckpt, "stage2_ckpt": stage2_ckpt,
                            "stage1_mask_file": args.stage1_mask_file, "train_ddim_steps": steps,
                            "n_val_samples": args.n_val_samples,
                            "loss_type": args.loss_type, "focal_gamma": args.focal_gamma,
                            "focal_mix_weight": args.focal_mix_weight,
                            "class_weight_power": args.class_weight_power,
                            "gate_init": args.gate_init,
                            "residual_gate_enabled": model.generated_residual_gate.enabled,
                            **fusion_arch(vars(fold_args))}
            _maybe_save_topk(ckpt_dir, args.topk, topk_ckpts, epoch, float(val_stats["acc"]), ckpt_payload)

        print(f"[Fold {fold_id}] Best Val Acc = {best.acc:.4f}")
        fold_best_results.append(best.stats)

    save_kfold_summary(args.log_dir, fold_best_results,
                       stage1_ckpt_template=args.stage1_ckpt, stage2_ckpt_template=args.stage2_ckpt,
                       stage1_mask_file=args.stage1_mask_file, lr=args.lr, n_val_samples=args.n_val_samples,
                       loss_type=args.loss_type, focal_gamma=args.focal_gamma,
                       focal_mix_weight=args.focal_mix_weight, class_weight_power=args.class_weight_power,
                       gate_init=args.gate_init, residual_gate_enabled=not args.disable_residual_gate,
                       ablation_mode=args.ablation_mode)
