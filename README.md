Brain MRI Sequence Synthesis

Deep learning project that synthesizes brain MRI sequences (T1, T1ce, T2) using a separate trained model for each modality. It includes pretrained checkpoints, real vs. generated NIfTI volumes, and comparison figures to evaluate how closely synthetic scans match real ones.

Repository Structure
.
├── best_t1.pth              # Trained weights for T1
├── best_t1ce.pth            # Trained weights for T1ce
├── best_t2.pth              # Trained weights for T2
├── real_t1.nii.gz           # Sample real volumes
├── real_t1ce.nii.gz
├── real_t2.nii.gz
├── generated_t1.nii.gz      # Sample generated volumes
├── generated_t1ce.nii.gz
├── generated_t2.nii.gz
├── fairreal.nii.gz          # Real vs generated sample pair
├── fairgenerated.nii.gz
├── comparison_25.pdf        # Slice comparison
├── real_vs_generated_v2.png # Result figures
├── t1_vs_t1ce.png
├── t1_vs_t2.png
├── t2_layout2.png
├── requirements.txt
└── *.py / *.ipynb           # Training and inference code
Results
Figure	Description
real_vs_generated_v2.png	Real vs. generated scans side by side
t1_vs_t1ce.png	T1 vs. T1ce comparison
t1_vs_t2.png	T1 vs. T2 comparison
comparison_25.pdf	Slice-level comparison
Installation
bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt

Typical dependencies: torch, numpy, nibabel, matplotlib, scikit-image.

Usage
python
import torch

# Load a pretrained checkpoint (replace Model with your network class)
model = Model()
model.load_state_dict(torch.load("best_t1.pth", map_location="cpu"))
model.eval()

Viewing the sample volumes:

python
import nibabel as nib
img = nib.load("generated_t1.nii.gz").get_fdata()
print(img.shape)

Viewers such as 3D Slicer or ITK-SNAP can open the .nii.gz files directly.

Dataset

The full processed dataset (processed/, processed.zip, synth_dataset.zip) is several GB and is not included in this repository. Add a download link here (Google Drive, Kaggle, Hugging Face, etc.).

Original data source: add dataset name and citation here.

Notes
Models are trained separately for each sequence (T1, T1ce, T2).
Outputs are for research and educational purposes only, not for clinical use.
License

Add a license (e.g. MIT) before publishing.

Author

Your name · your email or LinkedIn
