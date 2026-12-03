"""Preprocessing, inference and measurements.

Everything here mirrors the preprocessing used in the training notebook:
Z-score on non-zero voxels, crop to 128^3, resize to 64^3.
"""
import gzip

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

TARGET_SHAPE = (240, 240, 155)
CROP = (slice(56, 184), slice(56, 184), slice(13, 141))
IMG_SIZE = 64
MODALITIES = ['FLAIR', 'T1', 'T1ce', 'T2']
LABEL_NAMES = {1: 'Necrotic core', 2: 'Edema', 3: 'Enhancing tumor'}


def guess_modality(filename):
    name = filename.lower()
    for ext in ('.nii.gz', '.nii'):
        if name.endswith(ext):
            name = name[: -len(ext)]
    if 'flair' in name:
        return 'FLAIR'
    if any(tag in name for tag in ('t1ce', 't1gd', 't1c', 't1_ce', 't1-ce', 'contrast')):
        return 'T1ce'
    if 't2' in name:
        return 'T2'
    if 't1' in name:
        return 'T1'
    return '(ignore)'


def read_nifti(raw):
    if raw[:2] == b'\x1f\x8b':
        raw = gzip.decompress(raw)
    img = nib.Nifti1Image.from_bytes(raw)
    data = np.squeeze(np.array(img.dataobj, dtype=np.float32))
    if data.ndim != 3:
        raise ValueError(f'Expected a 3D volume but the file has {data.ndim} dimensions.')
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    return data, img.affine.copy(), zooms


def make_plan(shape, target=TARGET_SHAPE):
    plan = []
    for s, t in zip(shape, target):
        if s >= t:
            start = (s - t) // 2
            plan.append((slice(start, start + t), slice(0, t)))
        else:
            off = (t - s) // 2
            plan.append((slice(0, s), slice(off, off + s)))
    return plan


def fit(vol, plan, target=TARGET_SHAPE, fill=0):
    out = np.full(target, fill, dtype=vol.dtype)
    out[tuple(d for _, d in plan)] = vol[tuple(s for s, _ in plan)]
    return out


def restore(vol_fitted, plan, orig_shape, fill=0):
    out = np.full(orig_shape, fill, dtype=vol_fitted.dtype)
    out[tuple(s for s, _ in plan)] = vol_fitted[tuple(d for _, d in plan)]
    return out


def zscore_nonzero(volume):
    out = np.zeros_like(volume, dtype=np.float32)
    nonzero = volume > 0
    values = volume[nonzero]
    if values.size == 0:
        return out
    out[nonzero] = (values - values.mean()) / (values.std() + 1e-8)
    return out


def prepare(volumes):
    """volumes: dict modality -> 3D array in the original shape."""
    shape = volumes[MODALITIES[0]].shape
    plan = make_plan(shape)
    fitted = {m: fit(volumes[m], plan) for m in MODALITIES}
    stacked = np.stack([zscore_nonzero(fitted[m]) for m in MODALITIES])
    stacked = np.ascontiguousarray(stacked[:, CROP[0], CROP[1], CROP[2]])
    x = F.interpolate(torch.from_numpy(stacked).unsqueeze(0), size=(IMG_SIZE,) * 3,
                      mode='trilinear', align_corners=False)
    brain = torch.from_numpy((fitted['FLAIR'][CROP] > 0).astype(np.float32))[None, None]
    brain_small = F.interpolate(brain, size=(IMG_SIZE,) * 3, mode='trilinear',
                                align_corners=False)[0, 0].numpy() > 0.5
    return {'x': x, 'brain_small': brain_small, 'plan': plan, 'shape': shape}


@torch.no_grad()
def segment(model, prep, device):
    model = model.to(device).eval()
    logits = model(prep['x'].to(device))
    probs = torch.softmax(logits.float(), dim=1)[0].cpu()
    labels_small = probs.argmax(0).numpy().astype(np.uint8)
    up = F.interpolate(probs[None], size=(128, 128, 128), mode='trilinear', align_corners=False)[0]
    conf, lab = up.max(0)
    lab_f = np.zeros(TARGET_SHAPE, dtype=np.uint8)
    conf_f = np.ones(TARGET_SHAPE, dtype=np.float32)
    lab_f[CROP] = lab.numpy().astype(np.uint8)
    conf_f[CROP] = conf.numpy()
    labels = restore(lab_f, prep['plan'], prep['shape'])
    confidence = restore(conf_f, prep['plan'], prep['shape'], fill=1.0).astype(np.float16)
    return {'labels': labels, 'conf': confidence, 'labels_small': labels_small}


def compute_metrics(labels, conf, zooms, flair):
    vox_ml = float(np.prod(zooms)) / 1000.0
    wt = labels > 0
    masks = {
        'Whole tumor': wt,
        'Tumor core': (labels == 1) | (labels == 3),
        'Enhancing tumor': labels == 3,
        'Necrotic core': labels == 1,
        'Edema': labels == 2,
    }
    voxels = {k: int(m.sum()) for k, m in masks.items()}
    volumes = {k: round(v * vox_ml, 2) for k, v in voxels.items()}
    brain_ml = float((flair > 0).sum()) * vox_ml
    out = {
        'voxels': voxels,
        'volumes_ml': volumes,
        'brain_ml': round(brain_ml, 1),
        'tumor_pct_of_brain': round(100 * volumes['Whole tumor'] / brain_ml, 2) if brain_ml > 0 else 0.0,
        'has_tumor': voxels['Whole tumor'] >= 30,
        'best_axial': int(wt.sum(axis=(0, 1)).argmax()),
        'centroid': None,
        'extent_mm': None,
        'tumor_conf': None,
        'low_conf_frac': None,
    }
    if wt.any():
        coords = np.argwhere(wt)
        out['centroid'] = [int(round(c)) for c in coords.mean(axis=0)]
        out['extent_mm'] = [round(float(e), 1) for e in (coords.max(0) - coords.min(0) + 1) * np.array(zooms)]
        c = conf[wt].astype(np.float32)
        out['tumor_conf'] = round(float(c.mean()), 3)
        out['low_conf_frac'] = round(float((c < 0.6).mean()), 3)
    return out


def review_flag(metrics, threshold):
    if not metrics['has_tumor']:
        return 'none', 'No clear tumor region was found in this scan.'
    if metrics['tumor_conf'] < threshold or metrics['low_conf_frac'] > 0.35:
        return 'review', 'The model is unsure about parts of the tumor. Please inspect the slices closely.'
    return 'ok', 'The model is fairly confident. A qualified reader should still verify the result.'


def dice(a, b, smooth=1.0):
    a = a.astype(bool).ravel()
    b = b.astype(bool).ravel()
    inter = np.logical_and(a, b).sum()
    return float((2 * inter + smooth) / (a.sum() + b.sum() + smooth))


def labels_to_nifti_bytes(labels, affine):
    out = labels.astype(np.uint8).copy()
    out[labels == 3] = 4
    return nib.Nifti1Image(out, affine).to_bytes()
