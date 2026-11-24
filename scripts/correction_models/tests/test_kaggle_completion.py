"""Synthetic orchestration/transport checks; these do not run real RoMa."""
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import nbformat
import numpy as np
import pytest

from scripts.correction_models.artifacts import save_verified, load_verified, digest
from scripts.correction_models.campaign import run_collection
from scripts.correction_models.config import main_config
from scripts.correction_models.runtime_adapters.cpu_completion import run_cpu_completion
from scripts.correction_models.runtime_adapters.kaggle_completion import run_kaggle_completion
from scripts.correction_models.runtime_adapters.drive_transfer import DriveTransfer, SourceCache
from scripts.visibility_localization.core import file_hash
from .conftest import fake_reader, FakeEncoder


class LocalDrive(DriveTransfer):
    """In-memory protocol substitute backed by a separate filesystem tree."""
    def __init__(self, root):
        super().__init__('test:', root/'cache', root/'auth', progress=None)
        self.storage = root/'remote'
        self.storage.mkdir()
        self.uploads = []
        self.fail_records = False

    def command(self, operation, *args):
        def path(value):
            value = str(value)
            return self.storage/value[5:] if value.startswith('test:') else Path(value)
        if operation == 'mkdir':
            path(args[0]).mkdir(parents=True, exist_ok=True)
        elif operation == 'lsjson':
            p = path(args[0])
            if '--stat' in args:
                return json.dumps({'Size': p.stat().st_size}).encode()
            return json.dumps([{'Name': p.name} for p in p.iterdir()]).encode()
        elif operation == 'copyto':
            src, dst = map(path, args[:2])
            if str(args[1]).startswith('test:'):
                if self.fail_records and '/records/' in str(args[1]):
                    raise RuntimeError('network failure')
                self.uploads.append(str(args[1]))
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        elif operation == 'cat':
            return path(args[0]).read_bytes()
        elif operation == 'deletefile':
            path(args[0]).unlink()
        else:
            raise AssertionError(operation)
        return b''


def test_transfer_assets_before_record_and_retry_pending(tmp_path):
    drive = LocalDrive(tmp_path)
    output = drive.local('experiment/results')
    asset = output/'kaggle_completion/maps/context.png'
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b'pixels')
    row = {'map_context': str(asset.relative_to(output)), 'map_context_sha256': file_hash(asset)}
    save_verified(output/'campaign.json', {'fixture': 'parent'})
    campaign = {'parent_campaign_sha256': file_hash(output/'campaign.json')}
    save_verified(output/'kaggle_completion/campaign.json', campaign)
    row['campaign_id'] = digest(campaign)
    record = output/'kaggle_completion/records/one.json'
    save_verified(record, row)
    drive.fail_records = True
    with pytest.raises(RuntimeError, match='network'):
        drive.commit(output, record, row)
    assert record.exists() and not (drive.storage/'experiment/results/kaggle_completion/records/one.json').exists()
    drive.fail_records = False
    drive.flush_pending(output)
    assert drive.uploads[-1].endswith('/records/one.json')
    assert drive.uploads[0].endswith('/maps/context.png')
    before = list(drive.uploads)
    drive.flush_pending(output)
    assert drive.uploads == before
    asset.write_bytes(b'changed')
    with pytest.raises(ValueError, match='overwrite'):
        drive.publish(asset)


def test_fetch_cache_checksum_space_and_path_guard(tmp_path, monkeypatch):
    drive = LocalDrive(tmp_path)
    (drive.storage/'file').write_bytes(b'known')
    expected = file_hash(drive.storage/'file')
    local = drive.fetch('file', expected)
    (drive.storage/'file').unlink()
    assert drive.fetch('file', expected) == local  # no network for verified cached file
    with pytest.raises(ValueError, match='Unsafe'):
        drive.local('../secret')
    (drive.storage/'other').write_bytes(b'other')
    monkeypatch.setattr(shutil, 'disk_usage', lambda _: SimpleNamespace(free=0))
    with pytest.raises(RuntimeError, match='disk'):
        drive.fetch('other')


def test_cooperative_lock_and_stale_marker(tmp_path):
    drive = LocalDrive(tmp_path)
    (drive.storage/'output').mkdir()
    with drive.writer('output'):
        assert (drive.storage/'output/_kaggle_writer.json').exists()
        with pytest.raises(RuntimeError, match='marker exists'):
            with drive.writer('output'):
                pass
    assert not (drive.storage/'output/_kaggle_writer.json').exists()


def test_source_cache_stages_only_selected_assets_and_rejects_changes(tmp_path):
    drive = LocalDrive(tmp_path)
    relative = 'dataset/Scene_01'
    folder = drive.storage/relative
    folder.mkdir(parents=True)
    np.savez(folder/'frame.npz', image_relpath='image.png')
    for name in ('image.png', 'map.png', 'dem.npy'):
        (folder/name).write_bytes(name.encode())
    meta = {'modes': {'aerial': {'map_path': 'map.png', 'dsm_path': 'dem.npy'}}}
    (folder/'reference.json').write_text(json.dumps(meta))
    item = dict(scene_id='Scene_01', path='/content/drive/MyDrive/'+relative+'/frame.npz',
        reference_json='/content/drive/MyDrive/'+relative+'/reference.json',
        source_identity={name: file_hash(folder/name) for name in ('frame.npz', 'image.png')})
    references = {name: file_hash(folder/name) for name in ('reference.json', 'map.png', 'dem.npy')}
    sources = SourceCache(drive, {'references': {'Scene_01': references}})
    sources.prepare(item)
    assert {p.name for p in (drive.cache/relative).iterdir()} == {
        'frame.npz', 'image.png', 'reference.json', 'map.png', 'dem.npy'}
    # A fresh source-cache object reuses checksum-verified files without transfers.
    shutil.rmtree(folder)
    SourceCache(drive, {'references': {'Scene_01': references}}).prepare(item)
    bad = dict(item, path='/content/drive/MyDrive/'+relative+'/changed.npz',
               source_identity={'changed.npz': 'incorrect'})
    folder.mkdir()
    (folder/'changed.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        SourceCache(drive, {'references': {'Scene_01': references}}).prepare(bad)


def test_legacy_technical_error_is_retained_and_retried_only_in_kaggle(tmp_path, selection, reference, monkeypatch):
    import scripts.correction_models.runtime_adapters.kaggle_completion as kaggle
    monkeypatch.setattr(kaggle, 'enable_mapped_rotation', lambda *a, **k: None)
    source = tmp_path/'selection.json'
    save_verified(source, selection)
    output = tmp_path/'output'
    backend = SimpleNamespace(config=main_config(), identity={'synthetic': True}, release_reference=lambda: None)
    encoder = FakeEncoder()
    def fail(*args):
        raise RuntimeError('synthetic technical failure')
    kwargs = dict(sample_reader=fake_reader, reference_reader=lambda *a: reference,
                  encoder=encoder, progress=None)
    with pytest.raises(RuntimeError, match='synthetic technical failure'):
        run_collection(source, backend, output, max_new_attempts=1, localizer=fail,
                       reference_fingerprint=lambda *a: {'fixture': 'map'}, **kwargs)
    legacy = next((output/'records').glob('*.json'))
    before = legacy.read_bytes()
    result = run_kaggle_completion(source, output, tmp_path/'runtime', backend=backend,
        localizer=lambda *a: dict(accepted=False, status='inference_complete', pred_xyz_enu=None), **kwargs)
    assert result['completed_attempts'] == 1 and legacy.read_bytes() == before
    row = load_verified(next((output/'kaggle_completion/records').glob('*.json')))
    assert row['retry_of_technical_attempts'] == [load_verified(legacy)['attempt_id']]


def test_resume_gpu_and_cpu_records_without_modification(tmp_path, selection, reference, monkeypatch):
    import scripts.correction_models.runtime_adapters.cpu_completion as cpu
    import scripts.correction_models.runtime_adapters.kaggle_completion as kaggle
    monkeypatch.setattr(cpu, 'enable_mapped_rotation', lambda *a, **k: None)
    monkeypatch.setattr(kaggle, 'enable_mapped_rotation', lambda *a, **k: None)
    source = tmp_path/'selection.json'
    save_verified(source, selection)
    output = tmp_path/'output'
    backend = SimpleNamespace(config=main_config(), identity={'synthetic': True}, release_reference=lambda: None)
    encoder = FakeEncoder()
    calls = []
    def localizer(*args):
        calls.append(True)
        return dict(accepted=False, status='inference_complete', pred_xyz_enu=None)
    kwargs = dict(sample_reader=fake_reader, reference_reader=lambda *a: reference,
                  localizer=localizer, encoder=encoder, progress=None)
    run_collection(source, backend, output, max_new_attempts=1,
                   reference_fingerprint=lambda *a: {'fixture': 'map'}, **kwargs)
    run_cpu_completion(source, output, tmp_path/'runtime', backend=backend, max_new_attempts=1, **kwargs)
    before = {p: p.read_bytes() for p in output.rglob('*') if p.is_file()}
    committed, prepared = [], []
    new = dict(kwargs, backend=backend, commit=lambda p, r: committed.append((p, r)),
               prepare=lambda item: prepared.append(item['sample_id']))
    result = run_kaggle_completion(source, output, tmp_path/'runtime', **new)
    assert result['completed_attempts'] == 3 and result['new_attempts'] == 1
    assert len(calls) == 3 and len(prepared) == 1
    row = committed[-1][1]
    assert row['condition'] == 'smoke_extreme' and row['execution']['device'] == 'cuda'
    assert all(p.read_bytes() == value for p, value in before.items())
    assert encoder.calls == 1  # paired invariant descriptor reused
    result = run_kaggle_completion(source, output, tmp_path/'runtime', **new)
    assert result['completed_attempts'] == 4 and len(calls) == 4
    backend.identity = {'synthetic': False}
    with pytest.raises(ValueError, match='differs from parent'):
        run_kaggle_completion(source, output, tmp_path/'runtime', **new)
    backend.identity = {'synthetic': True}
    result = run_kaggle_completion(source, output, tmp_path/'runtime', max_new_attempts=1920, **new)
    assert result['complete'] and result['completed_attempts'] == 1920
    from scripts.correction_models.dataset import load_dataset
    data = load_dataset(output/'dataset-kaggle-completed.json')
    assert len(data['rows']) == 1920 and all(p.read_bytes() == value for p, value in before.items())


def test_notebook_is_clean_and_all_cells_compile():
    path = Path(__file__).parents[1]/'notebooks/04_complete_collection_kaggle.ipynb'
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            assert cell.execution_count is None and cell.outputs == []
            compile(cell.source, str(path), 'exec')
    assert 'google.colab' not in path.read_text(encoding='utf-8')
    assert SourceCache.relative('/content/drive/MyDrive/PhD/proj/file') == 'PhD/proj/file'
    with pytest.raises(ValueError):
        SourceCache.relative('/unrelated/file')
