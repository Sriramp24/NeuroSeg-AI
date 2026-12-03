import numpy as np
import torch

from neuroseg import pipeline as P
from neuroseg.models import MODEL_REGISTRY


def phantom(shape=(240, 240, 155)):
    g = np.indices(shape).astype(np.float32)
    brain = (((g[0] - 120) / 70) ** 2 + ((g[1] - 120) / 80) ** 2 + ((g[2] - 77) / 60) ** 2) < 1
    rng = np.random.default_rng(0)
    return {m: (rng.random(shape).astype(np.float32) * 100 + 50) * brain for m in P.MODALITIES}


def test_fit_restore_roundtrip():
    for shape in [(240, 240, 155), (256, 256, 128), (200, 210, 160)]:
        plan = P.make_plan(shape)
        vol = np.random.rand(*shape).astype(np.float32)
        out = P.restore(P.fit(vol, plan), plan, shape)
        keep = tuple(s for s, _ in plan)
        assert np.allclose(out[keep], vol[keep])


def test_guess_modality():
    assert P.guess_modality('BraTS20_Training_001_flair.nii') == 'FLAIR'
    assert P.guess_modality('BraTS20_Training_001_t1ce.nii.gz') == 'T1ce'
    assert P.guess_modality('BraTS20_Training_001_t1.nii') == 'T1'
    assert P.guess_modality('BraTS20_Training_001_t2.nii') == 'T2'


def test_end_to_end_with_random_weights():
    vols = phantom()
    prep = P.prepare(vols)
    assert tuple(prep['x'].shape) == (1, 4, 64, 64, 64)
    for entry in MODEL_REGISTRY.values():
        res = P.segment(entry['cls']().eval(), prep, torch.device('cpu'))
        assert res['labels'].shape == vols['FLAIR'].shape
        assert set(np.unique(res['labels'])).issubset({0, 1, 2, 3})
        metrics = P.compute_metrics(res['labels'], res['conf'], (1.0, 1.0, 1.0), vols['FLAIR'])
        assert metrics['volumes_ml']['Whole tumor'] >= 0
