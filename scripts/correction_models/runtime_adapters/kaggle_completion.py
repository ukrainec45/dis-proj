"""Explicit GPU continuation in Kaggle; immutable Colab records remain untouched."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import time
import traceback

import cv2
import numpy as np

from scripts.visibility_localization.backend import localize
from scripts.visibility_localization.core import make_prior, stable_seed, degrade, file_hash
from scripts.visibility_localization.data import read_sample, load_reference
from ..artifacts import digest, load_verified, save_verified, manifest, code_identity, dependency_identity
from ..campaign import query_from_prior, verify_assets, file_hash_bytes
from ..config import main_config, APPROVED_ATTEMPTS
from ..contracts import CONDITIONS, label_outcome
from ..dataset import validate_rows
from ..embeddings import CampEncoder, cached_embedding
from ..features import extract_features
from ..profiling import Profile
from ..selection import validate_selection
from .mapped_rotation import enable_mapped_rotation


def _case(row):
    return row['scene_id'], row['sample_id'], float(row['sigma_xy_m']), row['condition']


def run_kaggle_completion(selection_path, output, runtime_root, *, checkpoint=None,
                       max_new_attempts=1, max_seconds=None, progress=print,
                       backend=None, encoder=None, sample_reader=read_sample, prepare=None,
                       reference_reader=load_reference, localizer=localize,
                       commit=None):
    """Resume by logical case, preserving GPU evidence and explicit Kaggle provenance."""
    if type(max_new_attempts) is not int or max_new_attempts <= 0:
        raise ValueError('max_new_attempts must be positive')
    if max_seconds is not None and (not np.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError('max_seconds must be positive or None')
    output, runtime_root = Path(output).resolve(), Path(runtime_root).resolve()
    parent = load_verified(output/'campaign.json')
    selection = load_verified(selection_path)
    validate_selection(selection)
    if (parent['selection_sha256'] != digest(selection) or parent['config'] != main_config()
            or parent['source_sha256'] != code_identity() or parent['dependency_sha256'] != dependency_identity()):
        raise ValueError('Parent selection/config/core source changed; Kaggle continuation refused')
    branch = output/'kaggle_completion'
    directories = [output/'records']
    inherited = {}
    campaign_ids = {output/'records': digest(parent)}
    for name in ('cpu_completion', 'cpu_completion_scipy_v1'):
        folder = output/name
        if (folder/'campaign.json').exists():
            old = load_verified(folder/'campaign.json')
            if old['parent_campaign_sha256'] != file_hash(output/'campaign.json'):
                raise ValueError('Continuation has another GPU parent')
            inherited[name] = file_hash(folder/'campaign.json')
            directories.append(folder/'records')
            campaign_ids[folder/'records'] = digest(old)
    if (branch/'campaign.json').exists():
        campaign_ids[branch/'records'] = digest(load_verified(branch/'campaign.json'))
    directories.append(branch/'records')
    rows, retry_errors = [], {}
    for directory in directories:
        for path in sorted(directory.glob('*.json')):
            row = load_verified(path)
            if row['campaign_id'] != campaign_ids.get(directory):
                raise ValueError('Record belongs to another campaign')
            if row['label']['technical_error'] and directory != branch/'records':
                retry_errors.setdefault(_case(row), []).append(row['attempt_id'])
                continue
            rows.append(row)
    if rows:
        validate_rows(rows)
    known = {_case(r): r for r in rows}
    expected_cases = {(r['scene_id'], r['sample_id'], float(sigma), condition)
                      for r in selection['rows'] for sigma in main_config()['sigma_xy_m']
                      for condition in CONDITIONS}
    if not set(known).issubset(expected_cases):
        raise ValueError('Saved attempt is outside the frozen selection')
    for path in (output/'records').glob('*.json'):
        if load_verified(path)['campaign_id'] != digest(parent):
            raise ValueError('GPU record belongs to another campaign')
    for row in rows:
        if row['label']['technical_error']:
            raise RuntimeError('Stored technical error found; inspect it before retrying: '+row['attempt_id'])
        verify_assets(row, output)
    def emit(message):
        if progress is not None:
            progress(message)
    emit(f'Validated {len(rows)}/{APPROVED_ATTEMPTS} saved attempts; remaining={APPROVED_ATTEMPTS-len(rows)}')
    if retry_errors:
        emit(f'Retrying {len(retry_errors)} legacy technical case(s) in a new Kaggle branch; old error files retained')
    if backend is None:
        from ..colab import initialize_backend
        backend = initialize_backend(runtime_root, checkpoint)
    if backend.config != main_config():
        raise ValueError('Kaggle localizer configuration changed')
    # GPU type and library versions may differ; weights and algorithm may not.
    for key, expected in parent['backend'].items():
        if key != 'cuda_execution' and backend.identity.get(key) != expected:
            raise ValueError('Kaggle model/source differs from parent: '+key)
    from ..environment import require_collection_cuda
    require_collection_cuda(backend)
    encoder = encoder or CampEncoder(backend)
    if encoder.identity != parent['encoder']:
        raise ValueError('Kaggle encoder differs from parent')
    frozen = manifest(stage='main', config=main_config(), references=parent['references'],
        encoder=parent['encoder'], localizer_settings=parent['localizer_settings'],
        backend=backend.identity, parent_campaign_sha256=file_hash(output/'campaign.json'),
        adapter_source_sha256=file_hash(__file__), selection_sha256=digest(selection),
        transfer_source_sha256=file_hash(Path(__file__).with_name('drive_transfer.py')),
        rotation_source_sha256=file_hash(Path(__file__).with_name('mapped_rotation.py')),
        execution_device='cuda', precision='upstream_gpu_autocast', mixed_execution=True,
        inherited_campaigns=inherited, parent_gpu_provenance=parent,
        limitation='Cross-platform numerical equality is not guaranteed; retain execution provenance.')
    campaign = branch/'campaign.json'
    if campaign.exists():
        if load_verified(campaign) != frozen:
            raise ValueError('Kaggle environment changed; restore it or create an explicit new revision')
    else:
        save_verified(campaign, frozen)
    if commit is not None:
        commit(campaign, None)
    kaggle_id = digest(frozen)
    enable_mapped_rotation(backend, output, runtime_root/'rotation_buffers', progress=progress)
    new_count, started = 0, time.monotonic()
    reference, scene = None, None
    from ..fingerprints import cached_reference_identity
    try:
        for item in sorted(selection['rows'], key=lambda r: (r['scene_id'], r['sample_id'])):
            sample = None
            for sigma in main_config()['sigma_xy_m']:
                for condition in CONDITIONS:
                    key = item['scene_id'], item['sample_id'], float(sigma), condition
                    if key in known:
                        continue
                    if new_count >= max_new_attempts or (max_seconds and time.monotonic()-started >= max_seconds):
                        return dict(complete=False, completed_attempts=len(rows), new_attempts=new_count,
                                    remaining=APPROVED_ATTEMPTS-len(rows), dataset=None)
                    emit(f'Kaggle BEGIN {item["scene_id"]}/{item["sample_id"]} sigma={sigma:g} {condition}')
                    if prepare is not None:
                        prepare(item)
                    if sample is None:
                        sample = sample_reader(item['path'], main_config()['pose_convention'], main_config()['max_image_side'])
                        if sample['source_identity'] != item['source_identity']:
                            raise ValueError('Source frame changed')
                    if scene != item['scene_id']:
                        backend.release_reference()
                        reference = None
                        if reference_reader is load_reference:
                            hashes = cached_reference_identity(item['reference_json'], 'aerial',
                                Path(selection_path).parent/'reference_fingerprints')
                            if hashes != parent['references'][item['scene_id']]:
                                raise ValueError('Reference changed')
                        reference = reference_reader(item['reference_json'], 'aerial')
                        if reference_reader is not load_reference and hasattr(reference, 'identity'):
                            if reference.identity != parent['references'][item['scene_id']]:
                                raise ValueError('Reference changed after staging')
                        scene = item['scene_id']
                    seed = stable_seed(main_config()['seed'], scene, item['sample_id'], sigma, 'prior')
                    prior, prior_meta = make_prior(sample['xyz_enu'], sample['rotation'], sigma,
                                                   main_config()['profiles']['main'], seed)
                    query = query_from_prior(prior, sample, digest(parent['references'][scene]), condition)
                    row = dict(attempt_id=digest([kaggle_id, *key]), campaign_id=kaggle_id,
                        scene_id=scene, sample_id=item['sample_id'], split=item['split'], spatial_group=item['spatial_group'],
                        sigma_xy_m=sigma, condition=condition, prior_seed=seed, prior_metadata=prior_meta,
                        query=asdict(query), features=None, embedding=None, map_context=None, unsupported_reason=None,
                        execution=dict(device='cuda', precision='upstream_gpu_autocast', campaign_id=kaggle_id))
                    if key in retry_errors:
                        row['retry_of_technical_attempts'] = retry_errors[key]
                    smoke_seed = stable_seed(main_config()['seed'], scene, item['sample_id'], 'smoke')
                    try:
                        # Reuse invariant GPU features/assets for a partially finished paired case.
                        paired = next((r for k, r in known.items() if k[:3] == key[:3]), None)
                        with Profile(getattr(backend, 'torch', None)) as feature_profile:
                            if paired is not None:
                                if paired['prior_metadata'] != prior_meta:
                                    raise ValueError('Kaggle prior differs from the saved GPU paired case')
                                for field in ('features', 'feature_metadata', 'embedding', 'map_context',
                                              'map_context_sha256', 'unsupported_reason'):
                                    if field in paired:
                                        row[field] = deepcopy(paired[field])
                                if row['features'] is not None:
                                    row['features'].update(fog_extreme=float(condition == 'fog_extreme'),
                                                           smoke_extreme=float(condition == 'smoke_extreme'))
                            else:
                                try:
                                    features, patch, metadata = extract_features(query, reference)
                                except ValueError as error:
                                    row['unsupported_reason'] = str(error)
                                else:
                                    patch_id = file_hash_bytes(patch)
                                    image_path = branch/'maps'/(patch_id+'.png')
                                    image_path.parent.mkdir(parents=True, exist_ok=True)
                                    if not image_path.exists() and not cv2.imwrite(str(image_path), cv2.cvtColor(patch, cv2.COLOR_RGB2BGR)):
                                        raise OSError('Could not save Kaggle map context')
                                    vector, meta = cached_embedding(encoder, patch, branch/'embeddings')
                                    descriptor = branch/'embeddings'/(meta['cache_key']+'.json')
                                    row.update(features=features, feature_metadata=metadata,
                                        map_context=str(image_path.relative_to(output)), map_context_sha256=file_hash(image_path),
                                        embedding=dict(path=str(descriptor.relative_to(output)), sha256=file_hash(descriptor),
                                                       dimension=len(vector), **meta))
                        row['feature_profile'] = feature_profile.result
                        image, _, _ = degrade(sample['rgb'], condition, main_config(), smoke_seed)
                        with Profile(getattr(backend, 'torch', None)) as profile:
                            prediction = localizer(backend, image, sample['K'], sample['dist'], reference,
                                                   prior, 'prior', stable_seed(seed, 'inference'))
                        row['localization_profile'] = profile.result
                        technical = prediction.get('status') == 'technical_error'
                        label = label_outcome(prior.xyz, prediction.get('pred_xyz_enu'), sample['xyz_enu'],
                                              prediction['accepted'], technical_error=technical)
                    except Exception as error:
                        prediction = dict(status='technical_error', accepted=False, pred_xyz_enu=None,
                            exception_type=type(error).__name__, exception=str(error), traceback=traceback.format_exc())
                        label = label_outcome(prior.xyz, None, sample['xyz_enu'], False, technical_error=True)
                    row.update(localization=prediction, label=label, smoke_seed=smoke_seed)
                    path = branch/'records'/(row['attempt_id']+'.json')
                    save_verified(path, row)
                    if commit is not None:
                        commit(path, row)
                    if label['technical_error']:
                        raise RuntimeError(f'Kaggle technical error saved at {path}: {prediction}')
                    known[key] = row
                    rows.append(row)
                    new_count += 1
                    emit(f'[{len(rows)}/{APPROVED_ATTEMPTS}] Kaggle inference saved; test outcomes hidden')
        validate_rows(rows, require_complete=True)
        dataset = output/'dataset-kaggle-completed.json'
        payload = dict(protocol_id=frozen['protocol_id'], rows=rows, provenance=frozen,
                       selection_sha256=digest(selection))
        if dataset.exists():
            if load_verified(dataset) != payload:
                raise ValueError('Combined Kaggle/GPU dataset changed')
        else:
            save_verified(dataset, payload)
        if commit is not None:
            commit(dataset, None)
        return dict(complete=True, completed_attempts=len(rows), new_attempts=new_count, remaining=0, dataset=str(dataset))
    finally:
        backend.release_reference()
