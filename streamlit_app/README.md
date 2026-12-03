# NeuroSeg AI: Streamlit front end

Upload the four MRI sequences of one patient (FLAIR, T1, T1ce, T2 as `.nii` or `.nii.gz`) and the app highlights
the tumor regions on every slice, measures the volumes, shows model confidence, and builds a 3D view.

**Research prototype. Not a medical device. Not for diagnosis.**

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app needs trained weights. After running the Colab notebook, download `attresunet3d.pth`, `unet3d.pth`,
`attention_cnn3d.pth` and `basic_cnn3d.pth` and place them in the `weights/` folder
(or upload a `.pth` file in the sidebar).

## Test it with real data

Use one patient folder from the BraTS 2020 training set, for example `BraTS20_Training_001`:
drop its four files `_flair`, `_t1`, `_t1ce`, `_t2` into the uploader (do **not** upload `_seg`).
Or paste the folder path into "Use a patient folder on this computer".

## Features

- Auto-detects which file is which sequence, with a manual check
- Axial, coronal and sagittal viewer with adjustable overlay, tumor outline and region toggles
- Tumor volumes in ml (whole tumor, tumor core, enhancing, necrotic core, edema) from the real voxel size
- Confidence map and a human-review flag with an adjustable threshold
- Interactive 3D surface view of the brain and tumor regions
- Compare all four models and see how much they agree
- Downloads: segmentation mask (.nii, BraTS labels), measurements (.csv), summary image (.png)

## Layout

```
app.py                  Streamlit interface
neuroseg/models.py      the three architectures (same as the notebook)
neuroseg/pipeline.py    preprocessing, inference, measurements
neuroseg/viz.py         overlays, summary image, 3D meshes
tests/test_pipeline.py  basic automated tests (pytest)
weights/                put the .pth files here
```

## Notes

- Preprocessing matches the notebook: Z-score on non-zero voxels, crop to 128^3, resize to 64^3.
- Scans that are not 240 x 240 x 155 are centre-cropped or padded to that size, and the mask is mapped back.
- The models were trained on a small BraTS subset at reduced resolution. Expect modest accuracy.
