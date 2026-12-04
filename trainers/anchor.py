# -*- coding: utf-8 -*-
"""
Anchor Predictor 训练（Stage-2 --residual 用 --anchor_ckpt 加载）。

    冻结 Stage-A（--stage1_ckpt）编码 CT / 冰冻 WSI -> condition_tokens；冻结 TitanAgg 聚合术后 WSI -> x0_real
    Anchor（models/diffusion/anchor.py）回归 x0_real：min ‖(z_anchor - x0_real) / σ_x0‖²
    固定训练 --epochs 个 epoch，逐 epoch 记录评估折 z-score 空间 R²

    python train.py anchor --stage1_ckpt ... --log_dir <dir>   # -> fold_k/anchor.pth, fold_k/anchor_results.json
特征缓存在 fold_k/anchor_cache.pt。
"""
import json
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config.paths import EXCEL, INTRA_WSI_DIR, POST_WSI_ROOT, AGG_PRETRAINED, X0_STATS_ROOT, STAGE1_RUN, STAGE1_MASK_FILE
from models.diffusion.anchor import AnchorPredictor
from trainers.stage2 import build_model, masked_inputs, post_wsi_features
from trainers.stage2_residual import cache_stage_a, z_r2
from utils.missing_modality import IndexedSubset, MODALITY_NAMES
from utils.pipeline import (LoadedFixedMaskManager, sample_keys, build_trimodal_dataset, iter_folds, load_stage_a_from_stage1_ckpt,
                            load_titanagg_from_ckpt, make_collate_fn, resolve_fold_ckpt, stage_a_arch)
from utils.utils import set_seed


def add_args(p):
    p.add_argument("--excel", default=EXCEL)
    p.add_argument("--wsi_dir", default=INTRA_WSI_DIR)
    p.add_argument("--post_wsi_root", default=POST_WSI_ROOT)
    p.add_argument("--log_dir", required=True)
    p.add_argument("--stage1_ckpt", default=STAGE1_RUN)
    p.add_argument("--stage1_mask_file", default=STAGE1_MASK_FILE)
    p.add_argument("--agg_ckpt", default=AGG_PRETRAINED)
    p.add_argument("--x0_stats_root", default=X0_STATS_ROOT)
    p.add_argument("--mode", choices=["intra", "all"], default="intra")
    p.add_argument("--hidden", type=int, default=0, help="0 = 线性")
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--folds", type=int, nargs="*", default=None)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)


def fit_anchor(toks_tr, real_tr, toks_te, real_te, sx, mu, args):
    """在训练折上训练 args.epochs 个 epoch；返回 (anchor, 每个 epoch 的 train z-MSE / test R² 记录)"""
    torch.manual_seed(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    anchor = AnchorPredictor(real_tr.size(1), args.mode, args.dropout, args.hidden)
    opt = torch.optim.AdamW(anchor.parameters(), lr=args.lr, weight_decay=args.wd)

    history = []
    for ep in range(1, args.epochs + 1):
        anchor.train()
        total, n = 0.0, 0
        for b in torch.randperm(len(real_tr), generator=g).split(64):
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(anchor(toks_tr[b]) / sx, real_tr[b] / sx)
            loss.backward()
            opt.step()
            total, n = total + float(loss) * len(b), n + len(b)
        anchor.eval()
        with torch.no_grad():
            r2 = z_r2(anchor(toks_te), real_te, mu, sx)
        history.append({"epoch": ep, "train_zmse": total / n, "test_r2": r2})
    return anchor.eval(), history


def run(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    full_ds = build_trimodal_dataset(args.excel, args.wsi_dir, args.post_wsi_root)
    mm = LoadedFixedMaskManager(mask_file=args.stage1_mask_file, expected_len=len(full_ds),
                                  expected_keys=sample_keys(full_ds))
    col = make_collate_fn(ct_crop_h=33)

    for fold_id, train_idx, val_idx, fold_dir, _ in iter_folds(full_ds, args.n_folds, args.seed, args.log_dir,
                                                               args.folds):
        test_idx = val_idx
        stage1_ckpt = resolve_fold_ckpt(args.stage1_ckpt, fold_id)
        cache_path = os.path.join(fold_dir, "anchor_cache.pt")
        if os.path.isfile(cache_path):
            c = torch.load(cache_path, map_location="cpu")
        else:
            args.stage_a_arch = stage_a_arch(stage1_ckpt)
            model = build_model(args, fold_id, device)
            load_stage_a_from_stage1_ckpt(model, stage1_ckpt, device=device)
            load_titanagg_from_ckpt(model, resolve_fold_ckpt(args.agg_ckpt, fold_id), device=device)
            enc = lambda b: (*masked_inputs(b, mm, device), post_wsi_features(b, device))
            c = {}
            for split, idx in (("train", train_idx), ("test", test_idx)):
                loader = DataLoader(IndexedSubset(full_ds, list(idx)), batch_size=1, shuffle=False,
                                    num_workers=args.num_workers, collate_fn=col)
                c[f"tok_{split}"], c[f"real_{split}"] = (t.cpu() for t in cache_stage_a(model, loader, enc, device))
            c["stage1_ckpt"] = stage1_ckpt
            torch.save(c, cache_path)
            del model
        assert c["stage1_ckpt"] == stage1_ckpt, "anchor_cache.pt 来自不同的 Stage-A，请删除后重跑"
        ttr, rtr, tte, rte = c["tok_train"], c["real_train"], c["tok_test"], c["real_test"]
        if any(tokens.size(1) != len(MODALITY_NAMES) for tokens in (ttr, tte)):
            raise ValueError(f"Anchor cache uses a different modality count: {cache_path}")
        sx, mu = rtr.std(0).clamp_min(1e-4), rtr.mean(0)
        base = {"test_r2_intra_as_is": z_r2(tte[:, 1], rte, mu, sx), "test_r2_train_mean": z_r2(mu.expand_as(rte), rte, mu, sx)}

        anchor, history = fit_anchor(ttr, rtr, tte, rte, sx, mu, args)
        r2 = history[-1]["test_r2"]
        print(f"[Fold {fold_id}] test R2={r2:.4f} (epoch {args.epochs})", flush=True)
        torch.save({"anchor": anchor.state_dict(), "mode": args.mode, "hidden": args.hidden, "dropout": args.dropout,
                    "cfg": vars_cfg(args), "test_r2": r2, "stage1_ckpt": stage1_ckpt},
                   os.path.join(fold_dir, "anchor.pth"))
        with open(os.path.join(fold_dir, "anchor_results.json"), "w") as f:
            json.dump({"cfg": vars_cfg(args), "baselines": base, "history": history}, f, indent=1)
        print(f"[Fold {fold_id}] baselines {base}")


def vars_cfg(args):
    return {k: getattr(args, k) for k in ("mode", "hidden", "dropout", "wd", "lr", "epochs")}
