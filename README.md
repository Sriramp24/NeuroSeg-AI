# NeuroSeg AI: Multimodal Brain Tumor MRI Segmentation

Brain tumor segmentation on the **BraTS 2020** dataset (FLAIR, T1, T1ce, T2) with four 3D deep learning models,
plus a **Streamlit web app** that highlights the tumor regions on an uploaded MRI study.

> **Research prototype. Not a medical device. Not for diagnosis or treatment decisions.**

## Models compared

| Model | Idea |
|---|---|
| Basic 3D CNN | Plain stack of 3D convolutions (baseline) |
| 3D U-Net | Encoder-decoder with skip connections |
| Attention 3D CNN | Plain 3D CNN with sigmoid attention blocks |
| Attention ResU-Net 3D | U-Net with residual blocks and attention-gated skip connections |

All models use the same data split, loss (cross-entropy + Dice), optimiser and epochs.

## Results (validation patients, Dice)

All four models were trained under identical conditions: 120 BraTS 2020 patients, patient-level 80/20 split,
50 epochs, Dice + cross-entropy loss, 64 x 64 x 64 volumes.

| Rank | Model | WT | TC | ET | Mean |
|---|---|---|---|---|---|
| 1 | **Attention ResU-Net 3D** | 0.8848 | 0.7670 | 0.6709 | **0.7743** |
| 2 | 3D U-Net | 0.8799 | 0.7491 | 0.6688 | 0.7659 |
| 3 | Attention 3D CNN | 0.8486 | 0.6820 | 0.6563 | 0.7290 |
| 4 | Basic 3D CNN | 0.8436 | 0.6705 | 0.6515 | 0.7219 |

WT = whole tumor, TC = tumor core, ET = enhancing tumor.

Key findings:
- The Attention ResU-Net 3D is best on all three regions and gains 0.0524 mean Dice over the Basic 3D CNN.
- Both U-Net style models beat the two plain 3D CNNs, mainly on tumor core. This supports the value of an
  encoder-decoder with skip connections.
- The gap between the top two models is small (0.0084 mean Dice) and comes from only 16 validation patients,
  so it should not be read as a firm ranking.
- Enhancing tumor is the hardest region for every model. It is small, and shrinking scans to 64^3 removes detail.

These scores come from a small held-out validation split at reduced resolution, so they are **not** comparable
with BraTS leaderboard scores.

## Repository layout

```
notebook/NeuroSeg_AI.ipynb   Google Colab notebook: EDA, preprocessing, training, comparison
streamlit_app/               Web app (upload MRI, overlay, volumes, confidence, 3D view)
```

## 1. Train the models (Google Colab)

1. Open `notebook/NeuroSeg_AI.ipynb` in Colab and select a **T4 GPU** runtime.
2. Get the BraTS 2020 training data (Kaggle: `awsaf49/brats20-dataset-training-validation`) into `/content/brats20`.
3. Run all cells. The notebook saves `basic_cnn3d.pth`, `unet3d.pth`, `attention_cnn3d.pth` and `attresunet3d.pth`.

## 2. Run the web app

```bash
cd streamlit_app
pip install -r requirements.txt
# copy the four .pth files into streamlit_app/weights/
streamlit run app.py
```

Upload the four sequences of one patient (`.nii` / `.nii.gz`): FLAIR, T1, T1ce, T2 (not the `_seg` file).
See `streamlit_app/README.md` for all features.

## Pipeline

Z-score normalisation on non-zero voxels, stack to 4 channels, label 4 mapped to 3, crop to 128^3,
resize to 64^3, patient-level train/validation split, random-flip augmentation, Dice + cross-entropy loss.

## Planned work

Uncertainty estimation with MC dropout, experiment tracking (MLflow), data versioning (DVC), Docker and a
FastAPI inference endpoint, and a transformer-based model.

## Dataset and license note

BraTS data are not included in this repository. Use of the dataset is subject to its own access terms.
