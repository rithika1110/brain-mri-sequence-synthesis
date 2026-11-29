# 🧠 Brain MRI Sequence Synthesis Using Deep Learning (BraTS 2021)

> Can AI generate realistic brain MRI scans? This project explores cross-modality brain MRI synthesis using deep learning. It generates missing MRI sequences (FLAIR, T1, T1ce and T2) from the other available modalities using a 2D U-Net architecture. The generated scans are evaluated against real MRI images using Whole SSIM, Brain SSIM and PSNR metrics on 251 validation patients.

---

## 📌 Table of Contents

1. Overview
2. Project Objectives
3. Key Features
4. Dataset
5. Model Architecture
6. Training Configuration
7. Repository Structure
8. Installation
9. Usage
10. Results and Evaluation
11. Performance Ranking
12. Limitations
13. Future Improvements
14. Citation and Acknowledgements
15. License

---

## 1. Overview

Magnetic Resonance Imaging (MRI) is an important medical imaging technique used to examine brain structures and identify abnormalities such as brain tumours.

However, acquiring multiple MRI sequences for every patient can be time-consuming and expensive. Some sequences, such as T1ce, also require the injection of a contrast agent.

This project focuses on **cross-modality MRI synthesis**, where a missing MRI sequence is generated using the other three available MRI modalities.

The system uses deep learning and a 2D U-Net architecture to learn the relationship between different MRI sequences and generate realistic brain MRI images.

The generated images are compared with real MRI scans to evaluate their quality and similarity.

### MRI Modalities

- **FLAIR:** Highlights abnormalities and lesions by suppressing fluid signals.
- **T1:** Provides anatomical details of brain structures.
- **T1ce:** Contrast-enhanced T1 imaging that helps highlight tumour-related regions.
- **T2:** Provides information about tissue abnormalities and fluid content.

---

## 2. Project Objectives

The main objectives of this project are:

- To generate missing brain MRI sequences using available MRI modalities.
- To develop a deep learning-based MRI synthesis model.
- To implement a 2D U-Net architecture with residual connections.
- To preserve important anatomical structures during image generation.
- To evaluate generated MRI images using SSIM and PSNR metrics.
- To compare the performance of different MRI target sequences.
- To investigate the potential of AI-based MRI synthesis for research and educational purposes.

---

## 3. Key Features

- Deep learning-based brain MRI sequence synthesis.
- Trained using the publicly available BraTS 2021 dataset.
- 2D U-Net architecture with encoder-decoder structure and skip connections.
- Three input MRI modalities and one predicted target modality.
- Brain-region-weighted reconstruction loss.
- Quantitative evaluation using Whole SSIM, Brain SSIM and PSNR.
- Evaluation performed on 251 validation patients.
- Generated MRI volumes saved in NIfTI (`.nii.gz`) format.
- Real-versus-generated MRI visualization and comparison.
- Separate evaluation of FLAIR, T1, T1ce and T2 sequences.

---

## 4. Dataset

**Dataset:** BraTS 2021 (Brain Tumor Segmentation Challenge)

The BraTS 2021 dataset contains multi-parametric MRI scans of patients with brain gliomas.

Each patient scan includes four MRI modalities:

| Modality | Description |
|---|---|
| FLAIR | Fluid-Attenuated Inversion Recovery |
| T1 | T1-weighted MRI |
| T1ce | Contrast-enhanced T1-weighted MRI |
| T2 | T2-weighted MRI |

### Data Preprocessing

The MRI dataset is preprocessed before training.

The preprocessing steps include:

1. Loading MRI volumes.
2. Extracting axial slices.
3. Resizing images to 128 × 128 pixels.
4. Normalizing image intensity values between 0 and 1.
5. Organizing the four MRI modalities into input and target sequences.
6. Preparing tumour segmentation masks for brain-region weighting.

### Dataset Format

Processed patient data is stored in compressed NumPy (`.npz`) format.

| Key | Shape | Description |
|---|---|---|
| `x` | `(slices, 4, 128, 128)` | Four MRI modalities |
| `seg` | `(slices, 128, 128)` | Tumour segmentation labels |

For each target sequence, the other three MRI modalities are provided as input, and the model predicts the missing sequence.

**Dataset Source:** [BraTS 2021 Challenge](http://braintumorsegmentation.org/)

Note: The complete processed dataset is not included in this repository because of GitHub file-size limitations.

---

## 5. Model Architecture

The project uses a **2D U-Net architecture with residual connections** for MRI sequence synthesis.

The model follows an encoder-decoder structure.

### Architecture Overview

**Input Layer**
- Three MRI input channels.
- Image resolution: 128 × 128.

**Encoder**
- Extracts spatial and anatomical features.
- Feature channels: 32, 64, 128 and 256.
- Uses convolutional layers and downsampling.

**Bottleneck**
- Feature channels: 512.
- Captures deeper image representations.

**Decoder**
- Reconstructs the MRI image.
- Uses transposed convolution for upsampling.
- Uses skip connections to preserve spatial information.

**Output Layer**
- 1 × 1 convolution.
- Produces one synthesized MRI target sequence.

### Architecture Flow

```text
Input MRI (3 Channels)
       |
       v
    Encoder
       |
  32 Channels
       |
  64 Channels
       |
 128 Channels
       |
 256 Channels
       |
       v
   Bottleneck
   512 Channels
       |
       v
    Decoder
       |
 256 Channels
       |
 128 Channels
       |
  64 Channels
       |
  32 Channels
       |
       v
  Output Layer
       |
       v
Generated MRI (1 Channel)
```

### Model Specifications

| Property | Value |
|---|---|
| Architecture | 2D U-Net |
| Parameters | 8.12 Million |
| Input Channels | 3 |
| Output Channels | 1 |
| Feature Channels | 32, 64, 128, 256, 512 |
| Image Resolution | 128 × 128 |
| In-plane Spacing | 1.5 mm |
| Connection Type | Skip Connections |

Each convolutional block uses two 3 × 3 convolutions with normalization and activation, along with a 1 × 1 residual shortcut.

---

## 6. Training Configuration

The model is trained using a brain-region-weighted reconstruction loss to improve the quality of generated MRI images.

### Training Parameters

| Item | Value |
|---|---|
| Model | 2D U-Net |
| Parameters | 8.12M |
| Input / Output | 3 modalities in, 1 target out |
| Loss Function | L1 + 0.5 × (1 − SSIM) |
| Brain Pixel Weight | 3× |
| Optimizer | AdamW |
| Learning Rate | 1e-4 |
| Weight Decay | 1e-4 |
| Training Schedule | 30 rounds |
| Patients per Round | 120 |
| Epochs per Round | 2 |
| Batch Size | 32 |
| Image Size | 128 × 128 |
| In-plane Spacing | 1.5 mm |

### Loss Function

The model uses a combination of L1 loss and SSIM-based loss.

The loss function is:

```text
Loss = L1 Loss + 0.5 × (1 - SSIM)
```

Brain pixels are weighted 3 times more than other pixels to give greater importance to brain-region reconstruction.

This encourages the model to preserve important anatomical structures while generating MRI sequences.

### Optimizer

AdamW optimizer is used with:

- Learning Rate: 0.0001
- Weight Decay: 0.0001

---

## 7. Repository Structure

```text
Brain-MRI-Sequence-Synthesis/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── best_t1.pth
├── best_t1ce.pth
├── best_t2.pth
│
├── real_t1.nii.gz
├── real_t1ce.nii.gz
├── real_t2.nii.gz
│
├── generated_t1.nii.gz
├── generated_t1ce.nii.gz
├── generated_t2.nii.gz
│
├── fairreal.nii.gz
├── fairgenerated.nii.gz
│
├── comparison_25.pdf
├── real_vs_generated_v2.png
├── t1_vs_t1ce.png
├── t1_vs_t2.png
├── t2_layout2.png
│
└── Training and Inference Files
    ├── *.py
    └── *.ipynb
```

Note: Include the FLAIR checkpoint and corresponding sample volumes in this structure if they are available in the repository.

---

## 8. Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/<your-username>/<repository-name>.git
```

### Step 2: Navigate to the Project

```bash
cd <repository-name>
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Requirements

The project uses the following Python libraries:

```text
torch
numpy
nibabel
matplotlib
scikit-image
tqdm
```

A GPU is recommended for model training. CPU can also be used for inference, although processing may take longer.

---

## 9. Usage

### 9.1 Load the Trained Model

Load the trained model checkpoint using PyTorch.

```python
import torch

model = UNet(in_ch=3, out_ch=1)

model.load_state_dict(
    torch.load("best_t1.pth", map_location="cpu")
)

model.eval()
```

### 9.2 Generate an MRI Sequence

Load the preprocessed patient data.

```python
import numpy as np
import torch

data = np.load("processed/BraTS2021_01597.npz")

x = data["x"].astype("float32")

inputs = torch.from_numpy(x[:, [1, 2, 3]])

with torch.no_grad():
    pred = model(inputs)
```

The three input channels represent the available MRI modalities, while the model predicts the missing target sequence.

Adjust the input modality indices according to the target sequence and the actual dataset channel order.

### 9.3 Save the Generated MRI Volume

The generated MRI volume can be saved in NIfTI format.

```python
import nibabel as nib
import numpy as np

volume = pred.squeeze(1).permute(1, 2, 0).numpy()

nib.save(
    nib.Nifti1Image(volume, affine=np.eye(4)),
    "generated_t1.nii.gz"
)
```

### 9.4 Visualize MRI Scans

The generated MRI volumes can be opened using:

- [3D Slicer](https://www.slicer.org/)
- [ITK-SNAP](https://www.itksnap.org/)

These tools allow visualization and comparison of real and generated brain MRI scans.

---

## 10. Results and Evaluation

The model performance was evaluated using **251 validation patients**.

Three quantitative evaluation metrics were considered:

**1. Whole SSIM**

Measures structural similarity between the real and generated MRI images across the whole image.

**2. Brain SSIM**

Measures structural similarity specifically within the brain region.

**3. PSNR (Peak Signal-to-Noise Ratio)**

Measures the reconstruction quality of generated MRI images compared with real images. A higher PSNR indicates better reconstruction quality.

### Table 1: Results on 251 Validation Patients

| Target | Whole SSIM | Brain SSIM | PSNR (dB) |
|---|---:|---:|---:|
| FLAIR | 0.9202 | 0.7314 | 19.72 |
| T1 | **0.9428** | **0.8058** | 20.47 |
| T1ce | 0.9189 | 0.7238 | 20.16 |
| T2 | 0.9365 | 0.7859 | **21.06** |

### Results Interpretation

- T1 achieved the highest Whole SSIM of 0.9428.
- T1 achieved the highest Brain SSIM of 0.8058.
- T2 achieved the highest PSNR of 21.06 dB.
- FLAIR achieved a Whole SSIM of 0.9202.
- T1ce achieved a Whole SSIM of 0.9189.

These results demonstrate that the model can reconstruct different MRI sequences with varying levels of structural similarity and image quality.

---

## 11. Performance Ranking

The following ranking compares the performance of all four MRI target sequences.

### Table 2: Ranking (1 = Best)

| Metric | 1st | 2nd | 3rd | 4th |
|---|---|---|---|---|
| Whole SSIM | T1 | T2 | FLAIR | T1ce |
| Brain SSIM | T1 | T2 | FLAIR | T1ce |
| PSNR | T2 | T1 | T1ce | FLAIR |

### Overall Observation

T1 performs best in terms of structural similarity, both across the entire image and within the brain region.

T2 performs best in terms of PSNR, indicating better reconstruction quality according to the peak signal-to-noise ratio metric.

The results also show that different MRI modalities have different reconstruction characteristics.

---

## 12. Limitations

Although the project demonstrates promising results, certain limitations remain:

- The model is trained and evaluated using the BraTS 2021 dataset.
- Generalization to other MRI datasets and scanner types has not been established.
- The 2D slice-wise architecture may produce inconsistencies between neighbouring slices.
- Images are resized to 128 × 128, which can result in the loss of fine anatomical details.
- MRI synthesis quality may vary depending on the target modality.
- The generated MRI scans have not been clinically validated.

**Important:** The generated MRI images are intended for research and educational purposes only. They should not be used for clinical diagnosis or treatment decisions.

---

## 13. Future Improvements

Possible future improvements include:

- Developing 3D U-Net architectures for better volumetric consistency.
- Exploring diffusion models for improved MRI image synthesis.
- Increasing image resolution to preserve fine anatomical structures.
- Evaluating the model on additional MRI datasets.
- Improving tumour-region reconstruction.
- Exploring age- and sex-conditioned MRI synthesis.
- Investigating more advanced evaluation metrics for anatomical similarity.
- Improving generalization across different MRI scanners and acquisition protocols.

---

## 14. Citation and Acknowledgements

This project uses the publicly available BraTS 2021 brain tumour dataset.

We acknowledge the researchers and contributors who made the dataset available for medical imaging research.

### References

1. U. Baid et al., *The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification*, arXiv:2107.02314, 2021.

2. B. H. Menze et al., *The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)*, IEEE Transactions on Medical Imaging, 2015.

---

## 15. License

This project is intended for research and educational purposes.

An appropriate open-source license, such as the MIT License, can be added to the repository.

The BraTS dataset is subject to its own terms of use and licensing conditions.

---

## 👩‍💻 Author

**Developed as a Deep Learning and Medical Image Synthesis Research Project.**

**Project:** Brain MRI Sequence Synthesis Using Deep Learning  
**Dataset:** BraTS 2021  
**Framework:** PyTorch  
**Architecture:** 2D U-Net  
**Domain:** Artificial Intelligence | Deep Learning | Medical Image Processing

---

⭐ If you find this project useful, consider giving the repository a star!
