# Brain MRI Sequence Synthesis (BraTS2021)

> Can AI generate realistic brain MRI scans? This project synthesizes **T1, T1ce and T2** brain MRI volumes using a dedicated deep learning model for each sequence, then benchmarks the results against real scans with side-by-side slices and cross-modality comparisons.

![Real vs Generated](real_vs_generated_v2.png)

---

## Table of Contents
1. [Overview](#overview)
2. [Highlights](#highlights)
3. [Dataset](#dataset)
4. [Model Architecture](#model-architecture)
5. [Repository Structure](#repository-structure)
6. [Installation](#installation)
7. [Usage](#usage)
8. [Results](#results)
9. [Limitations](#limitations)
10. [Citation and Acknowledgements](#citation-and-acknowledgements)
11. [License](#license)
12. [Author](#author)

---

## Overview

Acquiring multiple MRI sequences for every patient is time-consuming and costly, and some sequences (for example contrast-enhanced T1ce) require injecting a contrast agent. This project explores **cross-modality MRI synthesis**: generating a missing sequence from the other available ones.

Three separate models are trained, one per target sequence:

| Model | Target sequence | Checkpoint |
|---|---|---|
| T1 model | T1 | `best_t1.pth` |
| T1ce model | T1 with contrast (T1ce) | `best_t1ce.pth` |
| T2 model | T2 | `best_t2.pth` |

Generated volumes are saved as NIfTI (`.nii.gz`) and compared with the real scans.

## Highlights

- One dedicated model per MRI sequence (T1, T1ce, T2)
- 2D residual U-Net with skip connections, about 7.7M parameters (about 31 MB per checkpoint)
- Trained on the public **BraTS 2021** brain tumour dataset
- Outputs in NIfTI format, viewable in 3D Slicer or ITK-SNAP
- Pretrained weights and sample real vs. generated volumes included

## Dataset

Source: **BraTS 2021** (Brain Tumor Segmentation Challenge), multi-parametric MRI of glioma patients.

Each case was preprocessed and stored as a compressed `.npz` file (for example `BraTS2021_01597.npz`) containing:

| Key | Shape | Type | Description |
|---|---|---|---|
| `x` | `(slices, 4, 128, 128)` | float16, range 0 to 1 | Axial slices, 4 MRI modalities, resized to 128 x 128 and intensity-normalized |
| `seg` | `(slices, 128, 128)` | uint8 | Tumour segmentation labels |

For each target sequence, the model takes the **other three modalities as input (3 channels)** and predicts the missing one (1 channel).

The full processed dataset (`processed/`, `processed.zip`, about 5.3 GB, and `synth_dataset.zip`, about 4.5 GB) is **not included** in this repository because of GitHub's file size limits.

**Download:** _add your Google Drive / Kaggle / Hugging Face link here_

To get the raw data, register at the [BraTS 2021 challenge page](http://braintumorsegmentation.org/) or download it from Kaggle.

## Model Architecture

The checkpoints correspond to a **2D residual U-Net**:

```
Input (3 channels, 128 x 128)
   |
Encoder:  e1 (32) -> e2 (64) -> e3 (128) -> e4 (256)    [downsampling between levels]
   |
Bottleneck: mid (512)
   |
Decoder:  u4 + d4 (256) -> u3 + d3 (128) -> u2 + d2 (64) -> u1 + d1 (32)
          [transposed conv 2x2 upsampling + skip connections from encoder]
   |
Output: 1x1 convolution -> 1 channel (synthesized sequence)
```

Each block contains:
- Two 3x3 convolutions with normalization and activation
- A 1x1 convolution residual shortcut (`sk`)

| Property | Value |
|---|---|
| Input channels | 3 |
| Output channels | 1 |
| Feature widths | 32, 64, 128, 256, 512 |
| Encoder / decoder levels | 4 + bottleneck |
| Parameters | about 7.7 million |

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── best_t1.pth                 # Trained weights, T1 model
├── best_t1ce.pth               # Trained weights, T1ce model
├── best_t2.pth                 # Trained weights, T2 model
├── real_t1.nii.gz              # Real sample volumes
├── real_t1ce.nii.gz
├── real_t2.nii.gz
├── generated_t1.nii.gz         # Generated sample volumes
├── generated_t1ce.nii.gz
├── generated_t2.nii.gz
├── fairreal.nii.gz             # Real vs generated pair for fair comparison
├── fairgenerated.nii.gz
├── comparison_25.pdf           # Slice-level comparison
├── real_vs_generated_v2.png    # Result figures
├── t1_vs_t1ce.png
├── t1_vs_t2.png
├── t2_layout2.png
└── *.py / *.ipynb              # Training, inference, visualization code
```

## Installation

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

**Suggested `requirements.txt`:**
```
torch
numpy
nibabel
matplotlib
scikit-image
tqdm
```

A GPU is recommended for training; inference works on CPU.

## Usage

### 1. Load a pretrained model

```python
import torch

model = UNet(in_ch=3, out_ch=1)   # use the UNet class from this repo's code
model.load_state_dict(torch.load("best_t1.pth", map_location="cpu"))
model.eval()
```

### 2. Generate a sequence for one case

```python
import numpy as np

data = np.load("processed/BraTS2021_01597.npz")
x = data["x"].astype("float32")            # (slices, 4, 128, 128)

# Keep the 3 input modalities (drop the target one), then predict slice by slice
inputs = torch.from_numpy(x[:, [1, 2, 3]])  # adjust indices to your modality order
with torch.no_grad():
    pred = model(inputs)                    # (slices, 1, 128, 128)
```

### 3. Save as NIfTI and view

```python
import nibabel as nib

volume = pred.squeeze(1).permute(1, 2, 0).numpy()
nib.save(nib.Nifti1Image(volume, affine=np.eye(4)), "generated_t1.nii.gz")
```

Open the result in [3D Slicer](https://www.slicer.org/) or ITK-SNAP.

### 4. Inspect the provided samples

```python
import nibabel as nib
real = nib.load("real_t1.nii.gz").get_fdata()
fake = nib.load("generated_t1.nii.gz").get_fdata()
print(real.shape, fake.shape)
```

## Results

| Figure | Description |
|---|---|
| `real_vs_generated_v2.png` | Real vs. generated scans side by side |
| `t1_vs_t1ce.png` | T1 vs. T1ce comparison |
| `t1_vs_t2.png` | T1 vs. T2 comparison |
| `t2_layout2.png` | T2 layout comparison |
| `comparison_25.pdf` | Slice-level comparison across 25 slices |

**Quantitative metrics (fill in your numbers):**

| Sequence | PSNR (dB) | SSIM | MAE |
|---|---|---|---|
| T1 | - | - | - |
| T1ce | - | - | - |
| T2 | - | - | - |

## Limitations

- Trained and evaluated on BraTS 2021 only (glioma patients, a single acquisition protocol), so generalization to other scanners or pathologies is untested.
- A 2D slice-wise model can show slight inconsistencies between neighbouring slices.
- Images are downsampled to 128 x 128, so fine anatomical detail is lost.
- Generated scans are **not clinically validated**. For research and educational use only, not for diagnosis.

## Citation and Acknowledgements

Please cite the BraTS dataset if you use this work:

- U. Baid et al., *The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification*, arXiv:2107.02314, 2021.
- B. H. Menze et al., *The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)*, IEEE TMI, 2015.

## License

Add a license (for example MIT) before publishing. Note that the BraTS data has its own usage terms.
