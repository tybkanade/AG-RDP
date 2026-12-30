# AG-RDP: Anchor-Guided Residual Diffusion for Intraoperative Lung Adenocarcinoma Invasiveness Prediction

This repository contains the training and inference code for AG-RDP, a multimodal framework for intraoperative LUAD invasiveness prediction.  
Paper: *Anchor-Guided Residual Diffusion for Intraoperative Lung Adenocarcinoma Invasiveness Prediction* (Multimedia Systems, under review)

---

## Requirements

Python 3.11, PyTorch 2.6.0 (CUDA 12.4):

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

External slide encoders (download pretrained weights before running):
- **TITAN** slide encoder: https://huggingface.co/MahmoodLab/TITAN
- **CONCH v1.5** patch encoder: https://huggingface.co/MahmoodLab/CONCH (checkpoint `conch_ViT-B-16`)
- Slide preprocessing: **TRIDENT** v1.1.0 — https://github.com/mahmoodlab/TRIDENT

---

## Data Preparation

Set paths in `config/paths.py`:

```python
EXCEL       = "/path/to/cases.xlsx"      # label table (patient ID, label, WSI paths, CT path)
CT_NPY_DIR  = "/path/to/ct_npy/"         # CT volumes as .npy (resampled to 1.25 mm axial)
INTRA_WSI_DIR = "/path/to/intra_wsi/"    # frozen-section TITAN slide features (.h5)
POST_WSI_ROOT = "/path/to/post_wsi/"     # postoperative TITAN slide features (.h5, multiple per patient)
LOG_ROOT    = "./log"
```

Feature extraction from raw slides (TRIDENT + TITAN + CONCH) is handled outside this repository per TRIDENT's pipeline. See https://github.com/mahmoodlab/TRIDENT for instructions.

---

## Training Pipeline

Stages must be run in order. All use `python train.py <stage> --log_dir <output_dir> [options]`.

### Stage 0a — CT encoder pretraining
```bash
python train.py ct \
  --log_dir log/stage0_ct \
  --epochs 50 --lr 1e-4 --seed 42
```

### Stage 0b — Postoperative WSI aggregator (PAM)
```bash
python train.py wsi_post \
  --log_dir log/stage0_wsi \
  --epochs 50 --lr 1e-4 --seed 42
```

### Stage 1 — Bimodal condition encoder (CT + FS → CMAA)
```bash
python train.py stage1 \
  --log_dir log/stage1 \
  --ct_ckpt log/stage0_ct \
  --epochs 25 --lr 5e-5 --seed 42
```

### Anchor pre-training
```bash
python train.py anchor \
  --log_dir log/anchor \
  --stage1_ckpt log/stage1 \
  --epochs 30 --seed 42
```

### Stage 2 — Residual diffusion (CPD training)
```bash
python train.py stage2 \
  --log_dir log/stage2 \
  --stage1_ckpt log/stage1 \
  --anchor_ckpt log/anchor \
  --epochs 40 --seed 42
```

### Stage 3 — CMAA fusion classifier
```bash
python train.py stage3 \
  --log_dir log/stage3 \
  --stage2_ckpt log/stage2 \
  --stage1_ckpt log/stage1 \
  --epochs 40 --lr 3e-5 --seed 42
```

---

## Inference / Evaluation Only

```bash
python train.py stage3 \
  --log_dir log/eval_out \
  --stage2_ckpt log/stage2 \
  --stage1_ckpt log/stage1 \
  --eval_ckpt log/stage3 \
  --seed 42
```

---

## Reproducibility

| Setting | Value |
|---------|-------|
| Data split seed | 42 (5-fold stratified cross-validation) |
| Training seed | 42 (controls weight init, dropout, shuffle) |
| DDIM sample steps | 10 |
| n_val_samples | 1 |

For fully deterministic GPU execution, set:
```python
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```
Note: complete bit-exact reproducibility across PyTorch versions or hardware configurations is not guaranteed.

---

## GPU Timing (Table 5)

Measurements were taken on a single NVIDIA GeForce RTX 4090 D with:
- Batch size: 1
- Warm-up: 50 forward passes before timing
- Synchronization: `torch.cuda.synchronize()` before and after each timed section
- Repetitions: 100 passes; mean reported
- Precision: `torch.float32`
- Memory: `torch.cuda.max_memory_allocated()` reset before each pass

The frozen TITAN backbone and slide-level feature extraction are shared by all methods and excluded from all measurements.

---

## Baselines

See [baselines.md](baselines.md) for source repositories and reproduction notes for each comparison method.

---

## Citation

```bibtex
@article{agrdp2026,
  title={Anchor-Guided Residual Diffusion for Intraoperative Lung Adenocarcinoma Invasiveness Prediction},
  author={...},
  journal={Multimedia Systems},
  year={2026}
}
```

---

## License

The code in this repository is released under the MIT License.  
Clinical data are not publicly available due to patient privacy restrictions; see the paper's Data Availability Statement for access requests.
