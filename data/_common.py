# -*- coding: utf-8 -*-
"""
各数据集共用的预处理：
    - load_ct_volume    : 读取 CT .npy 并归一化为 [1, T, H, W]
    - labels_to_onehot  : 标签列 -> one-hot（非法标签为全 0）
    - read_h5_features  : 读取 h5 中的 'features'
"""
import glob
from pathlib import Path
from typing import List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

def load_ct_volume(
    path: str,
    use_zscore: bool = True,
    window: Optional[Tuple[float, float]] = None,
    to_112: bool = False,
    minmax_if_no_zscore: bool = True,
    global_mean: Optional[float] = None,
    global_std: Optional[float] = None,
    minmax_range: Optional[Tuple[float, float]] = None,
) -> torch.Tensor:
    """
    读取 CT .npy (H, W, D) -> [1, T=D, H, W]。

    处理顺序：window clip -> 归一化 -> 深度轴移到最前 -> （可选）H,W 插值到 112。
    归一化：
        use_zscore=True  : z-score；有 global_mean/std 时用全局统计量，否则逐 volume 计算
        use_zscore=False : minmax_if_no_zscore=True 时 min-max 到 [0,1]（或 minmax_range），否则不归一化
    """
    vol = np.load(path).astype("float32")

    if window is not None:
        lo, hi = window
        vol = np.clip(vol, lo, hi)

    if use_zscore:
        if global_mean is not None and global_std is not None:
            m, s = float(global_mean), float(global_std)
        else:
            m, s = float(vol.mean()), float(vol.std())
        vol = (vol - m) / (s + 1e-6)
    elif minmax_if_no_zscore:
        vmin, vmax = float(vol.min()), float(vol.max())
        if vmax > vmin:
            vol = (vol - vmin) / (vmax - vmin)
            if minmax_range is not None:
                a, b = minmax_range
                vol = vol * (b - a) + a

    vol = np.moveaxis(vol, -1, 0)    # (T, H, W)，深度 D 作为 T
    x = torch.from_numpy(vol)[None]  # [1, T, H, W]

    if to_112:
        T = x.shape[1]
        x = F.interpolate(x, size=(T, 112, 112), mode="trilinear", align_corners=False)

    return x.contiguous()


def labels_to_onehot(labels: pd.Series, label2idx: dict, num_classes: int) -> torch.Tensor:
    """标签字符串 -> one-hot [N, C]；不在 label2idx 中的标签为全 0 行。"""
    idx = torch.tensor(labels.map(label2idx).fillna(-1).astype(int).values, dtype=torch.long)
    valid = idx >= 0
    y = F.one_hot(idx.clamp(min=0), num_classes=num_classes).to(torch.float32)
    y[~valid] = 0.0
    return y


def read_h5_features(h5_path: str) -> torch.Tensor:
    """读取单张切片的 TITAN 向量，统一为 [768]。"""
    with h5py.File(h5_path, "r") as f:
        feature = torch.from_numpy(f["features"][:]).float().squeeze()
    if feature.shape != (768,):
        raise ValueError(f"Expected one 768-dimensional slide feature, got {tuple(feature.shape)}: {h5_path}")
    return feature


def list_case_h5(case_dir: Path, pattern: str = "*.h5", sort: bool = True,
                 raise_if_empty: bool = True, case_name: str = "") -> List[str]:
    """
    列出术后病理病例目录 case_dir 下的 h5 文件（按文件名排序）。
    目录不存在或为空时：raise_if_empty=True 报错，否则返回 []。
    """
    if not case_dir.exists():
        if raise_if_empty:
            raise FileNotFoundError(f"未找到术后病理目录: {case_dir}")
        return []
    h5_list = glob.glob(str(case_dir / pattern))
    if sort:
        h5_list = sorted(h5_list)
    if not h5_list and raise_if_empty:
        raise FileNotFoundError(f"{case_name or case_dir} 下没有找到任何 h5")
    return h5_list
