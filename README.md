<div align="center">

<img src="assets/hero_banner.png" alt="CXRNet — Pneumonia Classification from Chest X-Ray Images Using CNN" width="100%" />

<br/>

[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/ONNX-Supported-005CED?logo=onnx&logoColor=white)](#repository-structure)
[![Parameters](https://img.shields.io/badge/Params-5.64M-0F766E)](model/src/models.py)
[![Test AUROC](https://img.shields.io/badge/Locked%20Test%20AUROC-0.9658-2DD4BF)](#evaluation-results)
[![CheXpert AUROC](https://img.shields.io/badge/Stanford%20CheXpert-0.8378-F59E0B)](#external-unseen-generalization)
[![From Scratch](https://img.shields.io/badge/Training-100%25%20From%20Scratch-38BDF8)](#architecture-overview)
[![Type](https://img.shields.io/badge/Type-Course%20Project-F59E0B)](#)
[![Workflow](https://img.shields.io/badge/Built%20With-AI%20Assistance-818CF8)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-94A3B8)](LICENSE)

</div>

> [!NOTE]
> **Course Project & Transparency Note:** This repository is a university **Deep Learning** course project (`Department of Intelligent Medical Systems`) created strictly for educational purposes, not for clinical use. It is also worth noting that this project—including its codebase, experiments, and documentation—was built with **AI assistance**.

> [!IMPORTANT]
> **Strict Project Constraints:** This model is strictly **binary** (**`0 = Normal`** vs. **`1 = Pneumonia`** only; non-pneumonia thoracic diseases are excluded), trained **100% from scratch** with random `Kaiming / Xavier` initialization (**zero transfer learning** — no `ImageNet`, `ResNet`, `DenseNet`, or `PadChest`), and uses **zero auxiliary lung-segmentation or AI cropping models**.

---

## Highlights

- **Multi-Hospital & Multi-Age Cohort:** Trained and evaluated on **`31,993` binary frontal chest X-rays** across **5 public hospitals** (`50.3%` pediatric `<18y`, `49.7%` adult `18–94y`), with strict patient-group, `pHash`, and `SHA-256` leakage isolation.
- **High Performance & Calibration:** Achieves **`0.9658` Pooled AUROC** (`90.36%` Accuracy, `90.39%` Balanced Accuracy, `ECE = 0.0345`) on the locked `n = 6,580` test set (`0.9639 ± 0.0028` across 3 independent seeds).
- **True Unseen External Testing:** Evaluated zero-shot on **`400` balanced frontal images from Stanford CheXpert** (`0` SHA-256 overlap): **`0.8378` AUROC** (`0.8390 ± 0.0037` across 3 seeds), plus **`0.7805` AUROC** on Leave-One-Hospital-Out (`LOHO_no_HWCMC`).
- **Shortcut-Resistant Engineering:** Direct `224×224` resize (no letterbox zero-padding), `P1–P99` clipping + train-only `Z-score`, `BlurPool2d` anti-aliased downsampling, `14×14` final spatial feature map with **`CBAM` (Channel + Spatial Attention)**, horizontal flip strictly **disabled** to preserve cardiac asymmetry, and `Mixup` / `Cutout` / synthetic black-bar augmentation.
- **Full Codebase, Weights, Viewer & Datasets:** Includes complete architecture, training, preprocessing, calibration, and evaluation source code (`model/src/`), final trained weights (`model/checkpoint.pth`, `21.68 MB`, SHA-256 `6316107bd952887039d9c47cb045a7847a21a43ad6c79e42cd699d8e3d299736`, and `model/model.onnx`, `21.51 MB`), cohort manifest (`model/manifests/cohort_v9.csv`), standalone CLI & GUI inference (`model/predict.py`, `app/cxr_viewer.py`), and the processed `224×224` V10 datasets (`dataset/`).

---

## Architecture Overview

**`CXRNet`** is a custom single-channel (`1 × 224 × 224`) residual CNN with **`5,635,827` learnable parameters**.

```mermaid
flowchart LR
    I["Input Image<br/>1×224×224<br/>(P1–P99 + Z-Score)"] --> ST["Stem<br/>Conv3×3(s=2)+Conv3×3<br/>32×112×112"]
    ST --> S1["Stage 1<br/>BlurPool2d + 2 ResBlocks<br/>48×56×56"]
    S1 --> S2["Stage 2<br/>BlurPool2d + 2 ResBlocks<br/>96×28×28"]
    S2 --> S3["Stage 3<br/>BlurPool2d + 3 ResBlocks<br/>+ Dropout2d(0.10)<br/>192×14×14"]
    S3 --> S4["Stage 4 (Deepest · No Pool)<br/>2 ResBlocks + CBAM<br/>+ Dropout2d(0.10)<br/>320×14×14"]
    S4 --> HD["Head<br/>GAP → Dropout(0.35)<br/>→ Linear(320→1)<br/>→ ÷T(0.860) → Sigmoid"]
    HD --> OUT["P(Pneumonia) ∈ (0,1)<br/>≥ 0.370: Pneumonia<br/>< 0.370: Normal"]
```

| Design Element | Specification | Rationale |
|---|---|---|
| **Parameters** | `5,635,827` (`~5.64M`) | Balanced capacity for multi-age radiographs without overfitting (`21.68 MB` `.pth`) |
| **Conv2d Layers (`25`)** | `20× 3×3 (p=1)`, `4× 1×1 skip (p=0)`, `1× 7×7 CBAM (p=3)` | All `bias = False`; paired with `24× BatchNorm2d` and `ReLU` |
| **Stride** | `stride = 2` on `Stem conv1` only; `stride = 1` on all other `24` convs | Rapidly halves raw resolution once (`224 → 112`), then lets `BlurPool2d` downsample cleanly |
| **Pooling** | `3× BlurPool2d` + `CBAM` Avg/Max + Final `GAP` | No standard `MaxPool2d` in backbone; `BlurPool2d` prevents aliasing; `GAP` replaces flatten |
| **Stage 4 Resolution** | Kept at **`14 × 14`** (`196` cells) | `4×` finer spatial resolution than `7 × 7` (`49` cells) to preserve subtle pediatric infiltrates |
| **Padding Policy** | `p=1/3` preserves `(H, W)` for skip sums; `p=0` on `1×1`; **no image zero-padding** | Eliminates border/aspect-ratio shortcuts on resized images |
| **Output & Calibration** | `Linear(320→1) → ÷ T(0.860) → Sigmoid` + `BCEWithLogitsLoss` | Minimal binary formulation; temperature & threshold (`0.370`) fit strictly on Validation |
| **Regularization** | `DropPath (0.02→0.15)`, `Dropout2d (0.10)`, `Dropout (0.35)`, `Mixup (0.40)`, `Cutout`, `EMA (0.999)` | Prevents memorization and improves cross-hospital stability |

---

## Visual Results Gallery

### ROC Curves & Probability Calibration
![ROC Curves and Reliability Diagram](results/roc_and_calibration.png)

### Anti-Shortcut Stress Tests & Causal Occlusion
![Stress Robustness and Occlusion Grounding](results/robustness_and_occlusion.png)

### Subgroup Comparison Across Hospitals & Age Strata
![Subgroup AUROC Comparison](results/subgroups_comparison.png)

<details>
<summary><b>Click to view Grad-CAM Interpretability Gallery (<code>results/gradcam_gallery.png</code>)</b></summary>

![Grad-CAM Gallery](results/gradcam_gallery.png)

</details>

---

## Evaluation Results

### Locked Multi-Hospital Test Set (`n = 6,580`, Official `seed = 20261207`, `T = 0.860`, `th = 0.370`)

| Metric | Value |
|---|---|
| **Pooled AUROC** | **`0.9658`** *(3-seed mean: `0.9639 ± 0.0028`)* |
| **Accuracy / Balanced Accuracy** | **`90.36%`** / **`90.39%`** |
| **Sensitivity (Recall) / Specificity** | **`89.49%`** / **`91.28%`** |
| **F1-Score** | **`90.49%`** |
| **Expected Calibration Error (ECE)** | **`0.0345`** |
| **Confusion Matrix** | `TP = 3,015` · `TN = 2,931` · `FP = 280` · `FN = 354` |

#### By Age Group & Stratum
| Cohort / Age Bin | `n` | `AUROC` | Accuracy | Balanced Acc | Sensitivity | Specificity | `ECE` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Children (`<18y`)** | `3,347` | **`0.9421`** | `87.00%` | `86.70%` | `88.08%` | `85.33%` | `0.0536` |
| **Adults (`18–94y`)** | `3,232` | **`0.9793`** | `93.84%` | `93.52%` | `91.66%` | `95.37%` | `0.0205` |
| `<1y` (Infants) | `331` | `0.8153` | `74.92%` | `73.91%` | `81.38%` | `66.43%` | `0.0884` |
| `1–5y` | `530` | `0.8938` | `81.32%` | `81.12%` | `82.99%` | `79.24%` | `0.0761` |
| `6–17y` | `289` | `0.9462` | `88.58%` | `87.89%` | `84.82%` | `90.96%` | `0.0599` |
| `18–39y` | `1,063` | `0.9805` | `93.79%` | `93.63%` | `92.79%` | `94.47%` | `0.0244` |
| `40–64y` | `1,746` | `0.9792` | `93.99%` | `93.35%` | `90.30%` | `96.40%` | `0.0257` |
| `65+y` (Seniors) | `423` | `0.9755` | `93.38%` | **`93.38%`** | `93.81%` | `92.96%` | `0.0397` |

#### By Hospital & Radiographic View
| Hospital / View | `n` | `AUROC` | Accuracy | Balanced Acc | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| **Guangzhou** | `1,117` | **`0.9854`** | `94.81%` | `94.65%` | `95.01%` | `94.29%` |
| **RSNA (All)** | `3,420` | **`0.9781`** | `93.51%` | `93.22%` | `91.50%` | `94.94%` |
| — `RSNA AP` | `1,477` | `0.9777` | `92.96%` | `92.44%` | `93.52%` | `91.36%` |
| — `RSNA PA` | `1,943` | `0.9646` | `93.93%` | `90.29%` | `84.80%` | `95.79%` |
| **HWCMC** | `1,070` | `0.9276` | `85.05%` | `85.26%` | `84.14%` | `86.37%` |
| **Dhaka** | `647` | `0.8916` | `81.92%` | `81.13%` | `82.84%` | `79.43%` |
| **VinDr-PCXR** | `326` | `0.8313` | `76.38%` | `72.52%` | `67.65%` | `77.40%` |

### External Unseen Generalization

| Evaluation Set | `n` | `AUROC` | Acc / BA | Sens / Spec | Notes |
|---|---:|---:|---:|---:|---|
| **Stanford CheXpert** (`USA`, `0` overlap) | `400` | **`0.8378`** *(3-seed `0.8390 ± 0.0037`)* | `74.50%` / `74.50%` | `71.00%` / `78.00%` | `TP=142, TN=156, FP=44, FN=58`; `AP=0.8584`, `PA=0.8414`; `18–39y=0.9017` |
| **`LOHO_no_HWCMC`** (unseen pediatric hospital) | `1,070` | **`0.7805`** | `70.56%` / `72.17%` | `63.74%` / `80.60%` | Trained with `0` HWCMC images |

### Causal Occlusion & Robustness Summary
- **Outer `10%` Border Masked:** `AUROC = 0.9656` (**`Δ = -0.0002`** — negligible border reliance).
- **Central `60%` Lung Region Masked:** `AUROC = 0.6520` (**`Δ = -0.3137`** — causal reliance on lung parenchyma).
- **Stress Flip Rates:** Contrast `0.80×` (`0.00%`), Brightness `±0.05` (`0.32%–0.49%`), Brightness `±0.10` (`0.78%–1.08%`), Gamma `0.80/1.25` (`1.79%/1.64%`), Gaussian Noise `σ=0.02` (`3.43%`, `AUROC 0.9614`), Synthetic `8%` Black Frame (`ΔSpec +1.12 pts`).
- **Integrity Suite:** **`8 / 8 PASS`** (zero leakage, exact seed determinism).

---

## Repository Structure

```text
├── app/
│   └── cxr_viewer.py                      # Lightweight zero-CSV GUI inference viewer
├── dataset/
│   ├── Train/                             # 22,695 processed 224×224 PNGs + labels.csv
│   ├── Validation/                        # 2,718 processed 224×224 PNGs + labels.csv
│   ├── Test/                              # 6,580 processed 224×224 PNGs + labels.csv
│   └── External_Stanford/                 # 400 Stanford CheXpert JPEGs + labels.csv
├── model/
│   ├── checkpoint.pth                     # Final V10 PyTorch weights (21.68 MB, seed 20261207)
│   ├── model.onnx                         # Exported ONNX graph (21.51 MB)
│   ├── manifests/
│   │   ├── cohort_v9.csv                  # Exact 31,993-image cohort manifest
│   │   └── data_receipt_v9.json           # Dataset integrity receipt
│   ├── model_meta.json                    # Normalization stats, temperature & threshold
│   ├── lock.json                          # Full training config, history & SHA-256 checksum
│   ├── family_summary.json                # 3-seed validation selection summary
│   ├── predict.py                         # Standalone binary CLI inference script
│   └── src/                               # Training, architecture, decoding & evaluation code
│       ├── models.py                      # CXRNet (BlurPool2d, CBAM, ResBlock, GAP)
│       ├── trainer.py                     # Balanced sampler, AdamW, EMA, BN refresh
│       ├── preprocessing.py               # P1–P99 clipping, Z-score, stress & occlusion
│       ├── decoders.py                    # PNG/JPEG/DICOM decoding & border trimming
│       ├── augmentations.py               # RRC, rot, noise, black bars, cutout, Mixup
│       ├── metrics_utils.py               # AUROC, ECE, temperature & threshold fitting
│       ├── evaluate_v10.py                # Locked evaluation & figure generation
│       ├── train_v10.py                   # Training entrypoint
│       ├── gradcam.py                     # Grad-CAM visualization helper
│       └── config.py                      # Deterministic runtime & constants
├── results/
│   ├── roc_and_calibration.png
│   ├── robustness_and_occlusion.png
│   ├── subgroups_comparison.png
│   ├── gradcam_gallery.png
│   ├── locked_eval_summary.json
│   ├── external_eval_stanford_chexpert.json
│   └── model_comparison.csv
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## Quick Start (Single-Image Inference)

```bash
git clone https://github.com/AWS-LOL-rgb/Pneumonia-Classification-from-Chest-X-Ray-Images-Using-CNN.git
cd Pneumonia-Classification-from-Chest-X-Ray-Images-Using-CNN
pip install -r requirements.txt

# Predict on a PNG, JPEG, or single-frame DICOM chest X-ray
python model/predict.py --image path/to/chest_xray.png

# Structured JSON output
python model/predict.py --image path/to/chest_xray.dcm --json

# Launch the lightweight zero-CSV GUI viewer
python app/cxr_viewer.py
```

---

## Datasets Included (V10 Processed 224×224 Cohort)

The exact **`31,993`** processed `224×224` binary PNGs (`dataset/Train: 22,695` · `dataset/Validation: 2,718` · `dataset/Test: 6,580`) and **`400`** external evaluation JPEGs (`dataset/External_Stanford`) used in V10 are included directly in this repository, curated from these six public sources:

1. **Guangzhou Pediatric CXR (Kermany et al., 2018):** [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) · [Mendeley Data v2](https://data.mendeley.com/datasets/rscbjbr9sj/2)
2. **Dhaka Pediatric CXR (`BDCXR-3257`):** [Figshare DOI: `10.6084/m9.figshare.32086362.v1`](https://doi.org/10.6084/m9.figshare.32086362.v1)
3. **HWCMC Pediatric Pneumonia Dataset:** [Zenodo Record `13744272`](https://zenodo.org/records/13744272)
4. **VinDr-PCXR `v1.0.0` (Vietnam):** [PhysioNet](https://physionet.org/content/vindr-pcxr/1.0.0/#files-panel)
5. **RSNA Pneumonia Detection Challenge (NIH / USA):** [Kaggle](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge) · [Radiology: AI](https://doi.org/10.1148/ryai.2019180041)
6. **Stanford CheXpert (External Unseen Test, Irvin et al., 2019):** [Stanford ML Group](https://stanfordmlgroup.github.io/competitions/chexpert/) · [AAAI 2019 Paper](https://arxiv.org/abs/1901.07031)

---

## Key Methodological References

- **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** *Deep Residual Learning for Image Recognition.* CVPR.
- **Zhang, R. (2019).** *Making Convolutional Networks Shift-Invariant Again (BlurPool).* ICML.
- **Woo, S., Park, J., Lee, J.-Y., & Kweon, I. S. (2018).** *CBAM: Convolutional Block Attention Module.* ECCV.
- **Raghu, M., Zhang, C., Kleinberg, J., & Bengio, S. (2019).** *Transfusion: Understanding Transfer Learning for Medical Imaging.* NeurIPS.
- **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** *On Calibration of Modern Neural Networks.* ICML.
- **Zhang, H., Cisse, M., Dauphin, Y. N., & Lopez-Paz, D. (2018).** *mixup: Beyond Empirical Risk Minimization.* ICLR.

---

## Author

**Aws D.Sadik** — Department of Intelligent Medical Systems (`2026`)
