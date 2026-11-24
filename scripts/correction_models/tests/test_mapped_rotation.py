"""Pixel and provenance checks; no full-size Colab/GPU memory claim."""
import gc
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.visibility_localization.backend import bind_upstream
from scripts.correction_models.artifacts import code_identity, load_verified, save_verified
from scripts.correction_models.runtime_adapters.mapped_rotation import MappedCV, enable_mapped_rotation


def rotation(source, angle):
    radians = angle/180*np.pi
    rows, columns = source.shape[:2]
    sin, cos = abs(np.sin(radians)), abs(np.cos(radians))
    canvas = (int(rows*sin+columns*cos), int(columns*sin+rows*cos))
    affine = cv2.getRotationMatrix2D((columns//2, rows//2), angle, 1)
    affine[:, 2] += [(canvas[0]-columns)//2, (canvas[1]-rows)//2]
    return cv2.warpAffine(source, affine, canvas, borderValue=(0, 0, 0)), affine


@pytest.mark.parametrize('angle', [0., 37., -119., 90.])
def test_mapped_destination_matches_upstream_style_rotation_exactly(tmp_path, angle):
    source = np.random.default_rng(15).integers(0, 256, (97, 123, 3), dtype=np.uint8)
    original = source.copy()
    expected, matrix = rotation(source, angle)
    proxy = MappedCV(tmp_path, threshold_bytes=0, progress=None)
    actual, actual_matrix = bind_upstream(rotation, cv2=proxy)(source, angle)
    assert isinstance(actual, np.memmap)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_matrix, matrix)
    np.testing.assert_array_equal(source, original)
    assert len(list(tmp_path.glob('rotation-*.dat'))) == 1
    # Keep a crop alive: its backing file must survive until all views are gone.
    crop = actual[3:12, 2:14]
    del actual
    gc.collect()
    assert len(list(tmp_path.glob('rotation-*.dat'))) == 1
    np.testing.assert_array_equal(crop, expected[3:12, 2:14])
    del crop
    gc.collect()
    assert not list(tmp_path.glob('rotation-*.dat'))


def test_local_disk_budget_is_checked_before_allocating(tmp_path, monkeypatch):
    import scripts.correction_models.runtime_adapters.mapped_rotation as adapter
    monkeypatch.setattr(adapter.shutil, 'disk_usage', lambda _: SimpleNamespace(free=0))
    proxy = MappedCV(tmp_path, threshold_bytes=0, progress=None)
    with pytest.raises(RuntimeError, match='local disk'):
        proxy.warpAffine(np.zeros((10, 10, 3), np.uint8), np.eye(2, 3), (10, 10))
    assert not list(tmp_path.glob('*.dat'))


def test_adapter_records_addendum_without_rewriting_frozen_campaign(tmp_path):
    output, scratch = tmp_path/'results', tmp_path/'scratch'
    save_verified(output/'campaign.json', dict(frozen='synthetic test'))
    save_verified(output/'records'/'old.json', dict(attempt='synthetic test'))
    before = {p: p.read_bytes() for p in output.rglob('*.json')}
    source_before = code_identity()
    calls = []
    backend = SimpleNamespace(avl=SimpleNamespace(dumpRotateImage=rotation),
                              release_reference=lambda: calls.append('release'))
    info = enable_mapped_rotation(backend, output, scratch, progress=None)
    assert info['adapter'] == 'file-backed-warpAffine-destination-v1'
    assert calls == ['release']
    assert code_identity() == source_before
    assert all(p.read_bytes() == value for p, value in before.items())
    sessions = list((output/'sessions').glob('memory-adapter-*.json'))
    assert len(sessions) == 1 and load_verified(sessions[0]) == info
    assert enable_mapped_rotation(backend, output, scratch, progress=None) == info
    assert len(list((output/'sessions').glob('*.json'))) == 1
    backend.avl.dumpRotateImage.__globals__['cv2'].threshold_bytes = 0
    mapped, _ = backend.avl.dumpRotateImage(np.zeros((12, 14, 3), np.uint8), 32.)
    events = [load_verified(p) for p in (output/info['memory_events']).glob('*.json')]
    assert {e['stage'] for e in events} == {'rotation_begin', 'rotation_end'}
    assert all('rss_bytes' in e and 'available_ram_bytes' in e for e in events)
    del mapped
    gc.collect()
    assert not list(scratch.glob('*.dat'))
