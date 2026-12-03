"""Plot helpers for the Streamlit front end."""
import io

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.colors import to_rgb
from scipy import ndimage
from skimage import measure

COLORS = {1: '#ff4d6d', 2: '#4cc9f0', 3: '#ffd60a'}
NAMES = {1: 'Necrotic core', 2: 'Edema', 3: 'Enhancing tumor'}
BG = '#0b1020'
PLANES = ['Axial', 'Coronal', 'Sagittal']


def n_slices(shape, plane):
    return shape[{'Axial': 2, 'Coronal': 1, 'Sagittal': 0}[plane]]


def take(vol, plane, idx):
    if plane == 'Axial':
        return vol[:, :, idx]
    if plane == 'Coronal':
        return vol[:, idx, :]
    return vol[idx, :, :]


def aspect(zooms, plane):
    if plane == 'Axial':
        return zooms[1] / zooms[0]
    if plane == 'Coronal':
        return zooms[2] / zooms[0]
    return zooms[2] / zooms[1]


def intensity_range(vol):
    pos = vol[vol > 0]
    if pos.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(pos, (1, 99.5))
    return float(lo), float(max(hi, lo + 1e-6))


def render_plane(bg, labels, plane, idx, zooms, alpha=0.55, contour=True,
                 classes=(1, 2, 3), rng=None, figsize=(4.6, 4.6), title=None):
    lo, hi = rng if rng else intensity_range(bg)
    img = np.clip((take(bg, plane, idx).astype(np.float32) - lo) / (hi - lo), 0, 1)
    lab = take(labels, plane, idx)
    fig, ax = plt.subplots(figsize=figsize, facecolor=BG)
    ax.set_facecolor(BG)
    ax.imshow(img.T, cmap='gray', origin='lower', aspect=aspect(zooms, plane), vmin=0, vmax=1)
    rgba = np.zeros(lab.shape + (4,), dtype=np.float32)
    for c in classes:
        m = lab == c
        if m.any():
            rgba[m] = (*to_rgb(COLORS[c]), alpha)
    ax.imshow(np.transpose(rgba, (1, 0, 2)), origin='lower', aspect=aspect(zooms, plane))
    if contour and (lab > 0).any():
        ax.contour((lab > 0).T.astype(np.float32), levels=[0.5], colors='white', linewidths=0.8)
    ax.set_title(title or f'{plane}  {idx}', color='white', fontsize=11, pad=6)
    ax.axis('off')
    fig.tight_layout(pad=0.4)
    return fig


def render_confidence(bg, conf, plane, idx, zooms, rng=None, figsize=(4.6, 4.6)):
    lo, hi = rng if rng else intensity_range(bg)
    img = np.clip((take(bg, plane, idx).astype(np.float32) - lo) / (hi - lo), 0, 1)
    c = take(conf, plane, idx).astype(np.float32)
    fig, ax = plt.subplots(figsize=figsize, facecolor=BG)
    ax.imshow(img.T, cmap='gray', origin='lower', aspect=aspect(zooms, plane), vmin=0, vmax=1)
    shown = np.ma.masked_where(c > 0.995, c)
    im = ax.imshow(shown.T, cmap='inferno', origin='lower', aspect=aspect(zooms, plane),
                   vmin=0.4, vmax=1.0, alpha=0.8)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.ax.tick_params(colors='white', labelsize=8)
    ax.set_title(f'Model confidence, {plane.lower()} {idx}', color='white', fontsize=11, pad=6)
    ax.axis('off')
    fig.tight_layout(pad=0.4)
    return fig


def summary_png(bg, labels, idxs, zooms, metrics, model_name, bg_name, alpha=0.55):
    fig = plt.figure(figsize=(13, 6.2), facecolor=BG)
    gs = fig.add_gridspec(2, 3, height_ratios=[5, 1.4])
    rng = intensity_range(bg)
    for col, plane in enumerate(PLANES):
        ax = fig.add_subplot(gs[0, col])
        idx = idxs[plane]
        img = np.clip((take(bg, plane, idx).astype(np.float32) - rng[0]) / (rng[1] - rng[0]), 0, 1)
        lab = take(labels, plane, idx)
        ax.imshow(img.T, cmap='gray', origin='lower', aspect=aspect(zooms, plane))
        rgba = np.zeros(lab.shape + (4,), dtype=np.float32)
        for c in (1, 2, 3):
            m = lab == c
            if m.any():
                rgba[m] = (*to_rgb(COLORS[c]), alpha)
        ax.imshow(np.transpose(rgba, (1, 0, 2)), origin='lower', aspect=aspect(zooms, plane))
        ax.set_title(f'{plane} {idx}', color='white', fontsize=11)
        ax.axis('off')
    ax = fig.add_subplot(gs[1, :])
    ax.axis('off')
    v = metrics['volumes_ml']
    text = (f'NeuroSeg AI  |  model: {model_name}  |  background: {bg_name}\n'
            f"Whole tumor {v['Whole tumor']} ml   Tumor core {v['Tumor core']} ml   "
            f"Enhancing tumor {v['Enhancing tumor']} ml   Edema {v['Edema']} ml\n"
            'Research prototype. Not a medical device. Not for diagnosis.')
    ax.text(0.01, 0.9, text, color='white', fontsize=10, va='top', linespacing=1.6)
    handles = [plt.Line2D([0], [0], marker='s', color='none', markerfacecolor=COLORS[c],
                          markersize=10, label=NAMES[c]) for c in (1, 2, 3)]
    ax.legend(handles=handles, loc='lower right', ncol=3, frameon=False, labelcolor='white')
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=140, facecolor=BG)
    plt.close(fig)
    return buf.getvalue()


def _mesh(mask, spacing, color, opacity, name, smooth=1.0):
    if mask.sum() < 20:
        return None
    m = np.pad(mask.astype(np.float32), 1)
    if smooth:
        m = ndimage.gaussian_filter(m, smooth)
    try:
        verts, faces, _, _ = measure.marching_cubes(m, 0.5, spacing=spacing)
    except (ValueError, RuntimeError):
        return None
    verts = verts - np.array(spacing)
    return go.Mesh3d(x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                     i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                     color=color, opacity=opacity, name=name, showlegend=True,
                     lighting=dict(ambient=0.55, diffuse=0.8, specular=0.2))


def figure_3d(labels_small, brain_small, zooms):
    spacing = tuple(float(z) * 2 for z in zooms)
    traces = [
        _mesh(brain_small, spacing, '#9aa5c4', 0.08, 'Brain', smooth=1.5),
        _mesh(labels_small == 2, spacing, COLORS[2], 0.25, NAMES[2]),
        _mesh(labels_small == 1, spacing, COLORS[1], 0.85, NAMES[1], smooth=0.6),
        _mesh(labels_small == 3, spacing, COLORS[3], 0.95, NAMES[3], smooth=0.6),
    ]
    fig = go.Figure([t for t in traces if t is not None])
    axis = dict(visible=False)
    fig.update_layout(
        scene=dict(xaxis=axis, yaxis=axis, zaxis=axis, aspectmode='data', bgcolor=BG),
        paper_bgcolor=BG, margin=dict(l=0, r=0, t=0, b=0), height=560,
        legend=dict(font=dict(color='white'), bgcolor='rgba(0,0,0,0)'),
    )
    return fig
