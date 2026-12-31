# AG-RDP: Anchor-Guided Residual Diffusion for Intraoperative Lung Adenocarcinoma Invasiveness Prediction

---

## Requirements

Python 3.11, PyTorch 2.6.0 (CUDA 12.4):

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Training consumes precomputed slide embeddings (`.h5`). To generate them from raw slides, use TRIDENT v1.1.0 (https://github.com/mahmoodlab/TRIDENT) with TITAN (https://huggingface.co/MahmoodLab/TITAN) and CONCH v1.5 (https://huggingface.co/MahmoodLab/CONCH, checkpoint `conch_ViT-B-16`).

---

## Data Preparation

Set paths in `config/paths.py`:

```python
EXCEL         = "/path/to/cases.xlsx"      # label table (patient ID, label, WSI paths, CT path)
CT_NPY_DIR    = "/path/to/ct_npy/"         # CT volumes as .npy (resampled to 1.25 mm axial, shape [1,33,51,51])
INTRA_WSI_DIR = "/path/to/intra_wsi/"      # frozen-section TITAN slide features (.h5, dim 768)
POST_WSI_ROOT = "/path/to/post_wsi/"       # postoperative TITAN slide features (.h5, multiple per patient)
```

---

## Training

```bash
python train.py ct --log_dir log/ct && \
python train.py wsi_post --log_dir log/wsi && \
python train.py stage1 --log_dir log/stage1 --ct_ckpt log/ct && \
python train.py anchor --log_dir log/anchor --stage1_ckpt log/stage1 --agg_ckpt log/wsi --stage1_mask_file log/stage1/fixed_missing_masks.pt && \
python train.py stage2 --log_dir log/stage2 --stage1_ckpt log/stage1 --agg_ckpt log/wsi --stage1_mask_file log/stage1/fixed_missing_masks.pt --anchor_ckpt 'log/anchor/fold_{fold_id}/anchor.pth' && \
python train.py stage3 --log_dir log/stage3 --stage2_ckpt log/stage2 --stage1_ckpt log/stage1 --agg_ckpt log/wsi --stage1_mask_file log/stage1/fixed_missing_masks.pt
```

Per-stage options: `python train.py <stage> -h`.

---

## Inference

```bash
python train.py stage3 --log_dir log/eval --stage2_ckpt log/stage2 --stage1_ckpt log/stage1 --agg_ckpt log/wsi --stage1_mask_file log/stage1/fixed_missing_masks.pt --eval_ckpt log/stage3
```

---

## Reproducibility

| Setting | Value |
|---------|-------|
| Data split seed | 42 (5-fold stratified cross-validation) |
| Training seed | 42 |
| DDIM sample steps | 10 |
| n_val_samples | 1 |

---

## Baselines

See [baselines.md](baselines.md) for source repositories and reproduction notes for each comparison method.

---

## License

The code in this repository is released under the MIT License.  
Clinical data are not publicly available due to patient privacy restrictions; see the paper's Data Availability Statement for access requests.
