#!/usr/bin/env bash
# AG-RDP full training pipeline. Set data paths in config/paths.py before running.
set -e
python train.py ct        --log_dir log/ct
python train.py wsi_post  --log_dir log/wsi
python train.py stage1    --log_dir log/stage1
python train.py anchor    --log_dir log/anchor
python train.py stage2    --log_dir log/stage2 --residual intra --anchor_ckpt 'log/anchor/fold_{fold_id}/anchor.pth'
python train.py stage3    --log_dir log/stage3
