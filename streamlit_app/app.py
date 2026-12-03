import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch

from neuroseg import pipeline as P
from neuroseg import viz as V
from neuroseg.models import MODEL_REGISTRY

APP_DIR = Path(__file__).parent
WEIGHT_DIR = APP_DIR / 'weights'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SECTIONS = ['Slice viewer', 'Tumor report', '3D view', 'Confidence map', 'Compare models', 'About']

st.set_page_config(page_title='NeuroSeg AI', page_icon='🧠', layout='wide',
                   initial_sidebar_state='expanded')

st.markdown("""
<style>
.block-container{padding-top:1.6rem;max-width:1250px}
.hero{background:linear-gradient(120deg,#3a2f9e 0%,#6C63FF 45%,#00b4d8 100%);padding:2rem 2.2rem;
border-radius:22px;color:#fff;margin-bottom:1rem;box-shadow:0 12px 34px rgba(108,99,255,.28)}
.hero h1{margin:0;font-size:2.5rem;font-weight:800;letter-spacing:-.5px;color:#fff}
.hero p{margin:.45rem 0 0;font-size:1.05rem;opacity:.93;color:#fff}
.chip{display:inline-block;background:rgba(255,255,255,.18);padding:.25rem .85rem;border-radius:999px;
font-size:.78rem;margin:.9rem .4rem 0 0}
.card{background:#151B2E;border:1px solid #232b45;border-radius:16px;padding:1rem 1.1rem;height:100%}
.card .t{font-size:.74rem;color:#9aa5c4;text-transform:uppercase;letter-spacing:.09em}
.card .v{font-size:1.85rem;font-weight:800;margin-top:.15rem;color:#fff}
.card .s{font-size:.8rem;color:#9aa5c4}
.step{background:#151B2E;border:1px dashed #33406b;border-radius:16px;padding:1.1rem 1.2rem;height:100%}
.step b{color:#8f88ff;font-size:1.5rem}
.warn{background:#2a1f24;border-left:4px solid #ff6b6b;padding:.7rem 1rem;border-radius:8px;
font-size:.85rem;color:#ffd6d6;margin:.8rem 0}
.pill-ok,.pill-warn,.pill-none{display:inline-block;padding:.35rem .9rem;border-radius:999px;font-weight:700;font-size:.95rem}
.pill-ok{background:#12372a;color:#5ee6a8}.pill-warn{background:#3b2a12;color:#ffbf5e}.pill-none{background:#26304d;color:#b8c2e0}
.legend{display:flex;gap:1.2rem;flex-wrap:wrap;margin:.3rem 0 .8rem;color:#c9d1ea;font-size:.88rem}
.dot{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:.4rem;vertical-align:-1px}
</style>
""", unsafe_allow_html=True)


class LocalFile:
    def __init__(self, path):
        self.name = os.path.basename(path)
        self._path = path

    def getvalue(self):
        with open(self._path, 'rb') as f:
            return f.read()


@st.cache_resource(show_spinner=False)
def get_model(name, path_str, mtime, blob):
    model = MODEL_REGISTRY[name]['cls']()
    source = io.BytesIO(blob) if blob is not None else path_str
    model.load_state_dict(torch.load(source, map_location='cpu'))
    return model.eval()


def weights_for(name):
    custom = st.session_state.custom_w.get(name)
    if custom is not None:
        return None, 0.0, custom
    path = WEIGHT_DIR / MODEL_REGISTRY[name]['file']
    if path.exists():
        return str(path), path.stat().st_mtime, None
    return None


def model_available(name):
    return weights_for(name) is not None


def run_model(name):
    path, mtime, blob = weights_for(name)
    model = get_model(name, path, mtime, blob)
    vol = st.session_state.vol
    res = P.segment(model, vol['prep'], DEVICE)
    res['metrics'] = P.compute_metrics(res['labels'], res['conf'], vol['zooms'], vol['data']['FLAIR'])
    st.session_state.results[name] = res
    return res


def load_volumes(mapping, sig):
    data, affine, zooms = {}, None, None
    for modality, f in mapping.items():
        arr, aff, z = P.read_nifti(f.getvalue())
        data[modality] = arr
        if affine is None:
            affine, zooms = aff, z
    shapes = {m: a.shape for m, a in data.items()}
    if len(set(shapes.values())) != 1:
        raise ValueError(f'The four volumes must have the same shape, but got {shapes}')
    prep = P.prepare(data)
    ranges = {m: V.intensity_range(a) for m, a in data.items()}
    st.session_state.vol = {'data': data, 'affine': affine, 'zooms': zooms, 'shape': prep['shape'],
                            'prep': prep, 'ranges': ranges, 'sig': sig}
    st.session_state.results = {}
    st.session_state.png = None


def set_slices(metrics, shape):
    c = metrics['centroid'] or [s // 2 for s in shape]
    st.session_state['idx_Axial'] = int(metrics['best_axial']) if metrics['has_tumor'] else shape[2] // 2
    st.session_state['idx_Coronal'] = int(c[1])
    st.session_state['idx_Sagittal'] = int(c[0])


def card(col, title, value, sub='', color='#6C63FF'):
    col.markdown(f"<div class='card' style='border-top:3px solid {color}'><div class='t'>{title}</div>"
                 f"<div class='v'>{value}</div><div class='s'>{sub}</div></div>", unsafe_allow_html=True)


def legend_html():
    items = ''.join(f"<span><span class='dot' style='background:{V.COLORS[c]}'></span>{V.NAMES[c]}</span>"
                    for c in (1, 2, 3))
    return f"<div class='legend'>{items}</div>"


for key, default in [('vol', None), ('results', {}), ('custom_w', {}), ('png', None), ('analyzed_sig', None)]:
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.markdown('### 🧠 NeuroSeg AI')
    st.caption('Brain tumor segmentation from multimodal MRI')
    model_name = st.selectbox('Segmentation model', list(MODEL_REGISTRY.keys()))
    st.caption(MODEL_REGISTRY[model_name]['blurb'])
    for n in MODEL_REGISTRY:
        st.markdown(f"{'✅' if model_available(n) else '⬜'} {n}")
    with st.expander('Load trained weights (.pth)'):
        up = st.file_uploader(f'Weights for {model_name}', type=['pth', 'pt'], key=f'w_{model_name}')
        if up is not None:
            st.session_state.custom_w[model_name] = up.getvalue()
            st.success('Weights loaded for this session.')
        st.caption(f"Or copy {MODEL_REGISTRY[model_name]['file']} into the weights folder.")
    st.divider()
    st.markdown('**Display**')
    bg_choice = st.selectbox('Background scan', P.MODALITIES, index=0)
    alpha = st.slider('Overlay opacity', 0.1, 1.0, 0.55, 0.05)
    contour = st.checkbox('Outline whole tumor', value=True)
    classes = st.multiselect('Show regions', [1, 2, 3], default=[1, 2, 3], format_func=lambda c: V.NAMES[c])
    st.divider()
    st.markdown('**Human review**')
    conf_thr = st.slider('Review threshold (mean confidence)', 0.5, 0.95, 0.80, 0.01)
    st.caption(f'Running on: {DEVICE.type.upper()}')

st.markdown("""
<div class='hero'>
<h1>🧠 NeuroSeg AI</h1>
<p>Upload a brain MRI study and see the tumor regions highlighted slice by slice, measured, and rebuilt in 3D.</p>
<span class='chip'>Multimodal MRI</span><span class='chip'>3D deep learning</span>
<span class='chip'>Confidence-aware review</span><span class='chip'>Research prototype</span>
</div>
""", unsafe_allow_html=True)
st.markdown("<div class='warn'><b>Research prototype.</b> This tool is for learning and research only. "
            "It is not a medical device and must not be used to diagnose patients or choose treatment.</div>",
            unsafe_allow_html=True)

st.subheader('1. Upload the MRI study')
c1, c2 = st.columns([3, 2])
with c1:
    uploads = st.file_uploader('Drop all four sequences together (.nii or .nii.gz): FLAIR, T1, T1ce and T2',
                               type=['nii', 'gz'], accept_multiple_files=True)
with c2:
    with st.expander('Which files do I need?', expanded=True):
        st.markdown("The model was trained on **BraTS-style** studies, so it needs the **four** sequences of one "
                    "patient as NIfTI files: **FLAIR, T1, T1ce (contrast) and T2**, skull-stripped and aligned. "
                    "Ordinary JPG or PNG photos of a scan cannot be used, because the model reads full 3D volumes.")
    with st.expander('Use a patient folder on this computer'):
        folder = st.text_input('Folder path', placeholder='/data/BraTS20_Training_001')

candidates = list(uploads or [])
if folder and os.path.isdir(folder):
    candidates = [LocalFile(os.path.join(folder, n)) for n in sorted(os.listdir(folder))
                  if n.lower().endswith(('.nii', '.nii.gz')) and '_seg' not in n.lower()]

mapping, ready = {}, False
if candidates:
    st.markdown('**Check the sequence assigned to each file**')
    cols = st.columns(min(len(candidates), 4))
    options = P.MODALITIES + ['(ignore)']
    chosen = []
    for i, f in enumerate(candidates):
        with cols[i % len(cols)]:
            guess = P.guess_modality(f.name)
            pick = st.selectbox(f.name, options, index=options.index(guess), key=f'assign_{f.name}')
            chosen.append((pick, f))
    picks = [p for p, _ in chosen if p != '(ignore)']
    ready = sorted(picks) == sorted(P.MODALITIES)
    if ready:
        mapping = {p: f for p, f in chosen if p != '(ignore)'}
    else:
        st.info('Assign each of FLAIR, T1, T1ce and T2 to exactly one file to continue.')

sig = tuple(sorted((m, f.name) for m, f in mapping.items())) if ready else None
if ready and st.button('🔬 Analyze scan', type='primary'):
    try:
        with st.status('Analyzing the scan...', expanded=True) as status:
            st.write('Reading the four NIfTI volumes')
            load_volumes(mapping, sig)
            st.write('Normalizing, cropping and resizing')
            if model_available(model_name):
                st.write(f'Running {model_name}')
                res = run_model(model_name)
                set_slices(res['metrics'], st.session_state.vol['shape'])
            status.update(label='Analysis complete', state='complete', expanded=False)
    except Exception as exc:
        st.error(f'Could not process these files: {exc}')

vol = st.session_state.vol
if vol is None:
    st.divider()
    a, b, c = st.columns(3)
    a.markdown("<div class='step'><b>1</b><br><br><b style='font-size:1.05rem'>Upload</b><br>"
               "Drop the FLAIR, T1, T1ce and T2 files of one patient.</div>", unsafe_allow_html=True)
    b.markdown("<div class='step'><b>2</b><br><br><b style='font-size:1.05rem'>Analyze</b><br>"
               "The model labels every voxel as background, necrotic core, edema or enhancing tumor.</div>",
               unsafe_allow_html=True)
    c.markdown("<div class='step'><b>3</b><br><br><b style='font-size:1.05rem'>Review</b><br>"
               "Scroll through slices, check tumor volumes and confidence, and download the mask.</div>",
               unsafe_allow_html=True)
    st.stop()

if not model_available(model_name):
    st.warning(f'No trained weights found for {model_name}. Copy {MODEL_REGISTRY[model_name]["file"]} from your '
               'Colab run into the weights folder, or upload it from the sidebar.')
    st.stop()

if model_name not in st.session_state.results:
    with st.spinner(f'Running {model_name}...'):
        res = run_model(model_name)
        set_slices(res['metrics'], vol['shape'])
res = st.session_state.results[model_name]
m = res['metrics']
state, message = P.review_flag(m, conf_thr)

st.divider()
st.subheader('2. Results')
k1, k2, k3, k4, k5 = st.columns(5)
card(k1, 'Whole tumor', f"{m['volumes_ml']['Whole tumor']} ml", f"{m['tumor_pct_of_brain']}% of brain", '#6C63FF')
card(k2, 'Tumor core', f"{m['volumes_ml']['Tumor core']} ml", 'necrotic + enhancing', V.COLORS[1])
card(k3, 'Enhancing tumor', f"{m['volumes_ml']['Enhancing tumor']} ml", 'active region', V.COLORS[3])
conf_txt = f"{m['tumor_conf'] * 100:.0f}%" if m['tumor_conf'] is not None else 'n/a'
card(k4, 'Mean confidence', conf_txt, 'inside the tumor', V.COLORS[2])
label = {'ok': ('pill-ok', '✅ Confident'), 'review': ('pill-warn', '⚠️ Review needed'),
         'none': ('pill-none', 'ℹ️ No tumor found')}[state]
k5.markdown(f"<div class='card' style='border-top:3px solid #888'><div class='t'>Review status</div>"
            f"<div style='margin:.5rem 0'><span class='{label[0]}'>{label[1]}</span></div>"
            f"<div class='s'>{message}</div></div>", unsafe_allow_html=True)

st.write('')
section = st.radio('View', SECTIONS, horizontal=True, label_visibility='collapsed')
bg = vol['data'][bg_choice]
rng = vol['ranges'][bg_choice]
shape = vol['shape']
zooms = vol['zooms']

if section == 'Slice viewer':
    def jump():
        set_slices(m, shape)

    top = st.columns([1, 3])
    top[0].button('🎯 Jump to tumor', on_click=jump)
    top[1].markdown(legend_html(), unsafe_allow_html=True)
    cols = st.columns(3)
    idxs = {}
    for col, plane in zip(cols, V.PLANES):
        key = f'idx_{plane}'
        n = V.n_slices(shape, plane)
        st.session_state[key] = min(max(int(st.session_state.get(key, n // 2)), 0), n - 1)
        with col:
            idxs[plane] = st.slider(f'{plane} slice', 0, n - 1, key=key)
            fig = V.render_plane(bg, res['labels'], plane, idxs[plane], zooms, alpha=alpha,
                                 contour=contour, classes=tuple(classes), rng=rng)
            st.pyplot(fig, use_container_width=True)
            V.plt.close(fig)
    st.session_state['idxs'] = idxs

elif section == 'Tumor report':
    whole = max(m['voxels']['Whole tumor'], 1)
    rows = [{'Region': k, 'Volume (ml)': m['volumes_ml'][k], 'Voxels': m['voxels'][k],
             '% of whole tumor': round(100 * m['voxels'][k] / whole, 1)}
            for k in ['Whole tumor', 'Tumor core', 'Enhancing tumor', 'Necrotic core', 'Edema']]
    table = pd.DataFrame(rows)
    left, right = st.columns([3, 2])
    with left:
        st.markdown('**Measured regions**')
        st.dataframe(table, hide_index=True, use_container_width=True)
        facts = {
            'Brain volume (ml)': m['brain_ml'],
            'Tumor share of brain (%)': m['tumor_pct_of_brain'],
            'Tumor centre (voxel x, y, z)': m['centroid'] or 'n/a',
            'Tumor extent (mm, x, y, z)': m['extent_mm'] or 'n/a',
            'Mean confidence in tumor': m['tumor_conf'] if m['tumor_conf'] is not None else 'n/a',
            'Low-confidence tumor voxels': f"{m['low_conf_frac'] * 100:.1f}%" if m['low_conf_frac'] is not None else 'n/a',
            'Voxel size (mm)': ' x '.join(f'{z:.2f}' for z in zooms),
        }
        st.markdown('**Scan facts**')
        st.dataframe(pd.DataFrame({'Measure': list(facts), 'Value': [str(v) for v in facts.values()]}),
                     hide_index=True, use_container_width=True)
    with right:
        parts = [(V.NAMES[c], m['voxels'][V.NAMES[c]]) for c in (1, 2, 3)]
        if sum(p[1] for p in parts) > 0:
            pie = go.Figure(go.Pie(labels=[p[0] for p in parts], values=[p[1] for p in parts], hole=0.55,
                                   marker=dict(colors=[V.COLORS[c] for c in (1, 2, 3)]), textinfo='percent'))
            pie.update_layout(title='Tumor composition', paper_bgcolor='rgba(0,0,0,0)', height=330,
                              font=dict(color='white'), margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(pie, use_container_width=True)
        else:
            st.info('No tumor voxels to chart.')
    wt_conf = res['conf'][res['labels'] > 0].astype(np.float32)
    if wt_conf.size:
        hist = px.histogram(x=wt_conf[:: max(1, wt_conf.size // 50000)], nbins=40,
                            labels={'x': 'Model confidence'}, color_discrete_sequence=['#6C63FF'])
        hist.update_layout(title='How sure is the model inside the tumor?', height=280, showlegend=False,
                           paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='white'),
                           margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(hist, use_container_width=True)
    notes = st.text_area('Reviewer notes', placeholder='Write observations for the report here...')
    st.markdown('**Downloads**')
    d1, d2, d3 = st.columns(3)
    d1.download_button('⬇️ Segmentation mask (.nii)', P.labels_to_nifti_bytes(res['labels'], vol['affine']),
                       file_name='neuroseg_mask.nii', mime='application/octet-stream')
    csv = table.assign(Model=model_name, Notes=notes).to_csv(index=False).encode()
    d2.download_button('⬇️ Measurements (.csv)', csv, file_name='neuroseg_measurements.csv', mime='text/csv')
    if d3.button('🖼️ Create summary image'):
        idxs = st.session_state.get('idxs') or {'Axial': m['best_axial'], 'Coronal': (m['centroid'] or [0, shape[1] // 2, 0])[1],
                                                 'Sagittal': (m['centroid'] or [shape[0] // 2, 0, 0])[0]}
        st.session_state.png = V.summary_png(bg, res['labels'], idxs, zooms, m, model_name, bg_choice, alpha)
    if st.session_state.png:
        st.image(st.session_state.png)
        st.download_button('⬇️ Download summary image (.png)', st.session_state.png,
                           file_name='neuroseg_summary.png', mime='image/png')

elif section == '3D view':
    st.markdown('Rotate with the mouse. The faint shell is the brain, coloured surfaces are tumor regions.')
    if st.toggle('Render 3D model', value=True):
        if 'fig3d' not in res:
            with st.spinner('Building 3D surfaces...'):
                res['fig3d'] = V.figure_3d(res['labels_small'], vol['prep']['brain_small'], zooms)
        if len(res['fig3d'].data) <= 1:
            st.info('No tumor surface to draw for this scan.')
        st.plotly_chart(res['fig3d'], use_container_width=True)

elif section == 'Confidence map':
    st.markdown('Warm colours mark voxels where the model was less certain. These are the places to check first.')
    idxs = st.session_state.get('idxs') or {'Axial': m['best_axial'], 'Coronal': shape[1] // 2, 'Sagittal': shape[0] // 2}
    cols = st.columns(3)
    for col, plane in zip(cols, V.PLANES):
        with col:
            fig = V.render_confidence(bg, res['conf'], plane, int(idxs[plane]), zooms, rng=rng)
            st.pyplot(fig, use_container_width=True)
            V.plt.close(fig)
    st.caption('Slices follow the sliders in the Slice viewer. Confidence is the highest class probability '
               'produced by the model. It is a useful hint, not a guarantee of correctness.')

elif section == 'Compare models':
    avail = [n for n in MODEL_REGISTRY if model_available(n)]
    st.markdown('Run every model that has trained weights and see how much they agree on this scan.')
    if len(avail) < 2:
        st.info('Add weights for at least two models to compare them.')
    elif st.button('⚖️ Run all available models'):
        with st.spinner('Running models...'):
            for n in avail:
                if n not in st.session_state.results:
                    run_model(n)
    done = [n for n in avail if n in st.session_state.results]
    if len(done) >= 2:
        rows = []
        for n in done:
            mm = st.session_state.results[n]['metrics']
            rows.append({'Model': n, 'Whole tumor (ml)': mm['volumes_ml']['Whole tumor'],
                         'Tumor core (ml)': mm['volumes_ml']['Tumor core'],
                         'Enhancing (ml)': mm['volumes_ml']['Enhancing tumor'],
                         'Mean confidence': mm['tumor_conf']})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        agree = np.array([[P.dice(st.session_state.results[a]['labels'] > 0, st.session_state.results[b]['labels'] > 0)
                           for b in done] for a in done])
        heat = px.imshow(agree, x=done, y=done, text_auto='.2f', zmin=0, zmax=1,
                         color_continuous_scale='Viridis', title='Agreement between models (Dice on whole tumor)')
        heat.update_layout(paper_bgcolor='rgba(0,0,0,0)', font=dict(color='white'), height=420)
        st.plotly_chart(heat, use_container_width=True)
        st.caption('High agreement does not prove correctness. Low agreement is a good reason for closer human review.')

else:
    st.markdown("""
**How it works.** The four MRI sequences are normalized (Z-score on brain voxels), stacked into a 4-channel volume,
cropped to 128 x 128 x 128 and resized to 64 x 64 x 64. The selected 3D network predicts one of four labels for every
voxel: background, necrotic core, edema or enhancing tumor. The prediction is scaled back to the original scan size so
that the overlay lines up with your images.

**Regions.** Whole tumor = necrotic core + edema + enhancing. Tumor core = necrotic core + enhancing.
Enhancing tumor = the active, contrast-taking part.

**Volumes** use the voxel size stored in the file. **Confidence** is the highest class probability per voxel.

**Limits.** The models were trained on a small subset of BraTS 2020 at reduced resolution, and they have not been
validated on any hospital data. Results can be wrong, especially for small enhancing regions or scans that differ from
BraTS. This is a student research prototype and must never replace a qualified radiologist.
""")
