"""Explicit CPU continuation of an immutable, partially collected GPU campaign.

GPU records/campaign are never rewritten. New records live in cpu_completion/;
the combined dataset has its own name and declares mixed device/precision use.
CPU float32 predictions are not claimed bitwise equivalent to GPU AMP results.
"""
from collections import OrderedDict
from copy import deepcopy
from dataclasses import asdict
import importlib
import os
from pathlib import Path
import random
from types import SimpleNamespace
import sys
import time
import traceback

import cv2
import numpy as np

from scripts.visibility_localization.backend import AnyVisLocBackend, bind_upstream, localize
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


class _CpuMatcher:
    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    def match(self, *args, **kwargs):
        kwargs['device'] = 'cpu'  # The vendored Roma_match otherwise hard-codes cuda.
        return self.model.match(*args, **kwargs)


class CpuBackend(AnyVisLocBackend):
    def seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        self.torch.manual_seed(seed)
        self.torch.use_deterministic_algorithms(True)
        cv2.setNumThreads(1)

    def synchronize(self):
        pass


class CpuEncoder(CampEncoder):
    def __init__(self, backend):
        super().__init__(backend)
        self.identity.update(execution_device='cpu', precision='float32')

    def __call__(self, rgb):
        from PIL import Image
        import torch
        import torch.nn.functional as F
        from Retrieval_Models.feature_extract import feature_fusion_all
        b = self.backend
        image = cv2.resize(rgb, (self.identity['size'], self.identity['size']), interpolation=cv2.INTER_LINEAR)
        tensor = b.methods['img_transform'](Image.fromarray(image)).unsqueeze(0).to('cpu')
        b.methods['retrieval_model'].eval()
        with torch.inference_mode():
            output = feature_fusion_all(b.methods, b.methods['retrieval_model'](tensor))
            if self.identity['normalization']:
                output = F.normalize(output, dim=-1)
        return output.detach().float().numpy().reshape(-1)


def initialize_cpu_backend(runtime_root, parent, checkpoint=None):
    """Use the same checked upstream/model weights, with CPU-only initialization."""
    import torch
    import yaml
    import shutil
    from ..colab import ensure_camp_checkpoint, camp_from_complete_checkpoint
    from scripts.visibility_localization.colab import checkout_upstream
    from scripts.visibility_localization.models import download_roma_weights
    runtime_root = Path(runtime_root)
    source = checkout_upstream(runtime_root/'Benchmark')
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    checkpoint = ensure_camp_checkpoint(checkpoint, cache_dir=os.environ.get('VISIBILITY_MODEL_CACHE'))
    expected = source/'Retrieval_Models/CAMP/weights/weights_0.9446_for_U1652.pth'
    expected.parent.mkdir(parents=True, exist_ok=True)
    if expected.resolve() != Path(checkpoint).resolve():
        if expected.exists() and file_hash(expected) != file_hash(checkpoint):
            raise ValueError('CAMP checkpoint conflict')
        if not expected.exists():
            shutil.copy2(checkpoint, expected)
    b = CpuBackend.__new__(CpuBackend)
    b.torch, b.source, b.config = torch, source, main_config()
    b.seed(b.config['seed'])
    b.avl = SimpleNamespace(**vars(importlib.import_module('avl_utils')))
    b.upstream_config = yaml.safe_load((source/'config_selectable_matchers.yaml').read_text())
    b.upstream_config.update(DEVICE='cpu', RETRIEVAL_METHODS=['CAMP'], MATCHING_METHODS=['Roma'],
        RETRIEVAL_TOPN=b.config['top_k'], RETRIEVAL_COVER=b.config['gallery_overlap']*100,
        RETRIEVAL_SIZE=b.config['retrieval_size'], BATCH_SIZE=b.config['retrieval_batch'])
    b.options = SimpleNamespace(device='cpu', pose_priori='p', visualize=False, strategy='Top1',
        disable_ref_feature_cache=True, resize_ratio=b.config['match_resize_ratio'],
        patch_scale=b.config['patch_scale'], PnP_method='P3P',
        pnp_reproj_error=b.config['pnp_reprojection_px'], pnp_iterations=b.config['pnp_iterations'],
        pnp_confidence=b.config['pnp_confidence'], match_keypoints=b.config['match_keypoints'])
    with camp_from_complete_checkpoint(source, checkpoint):
        b.methods = b.avl.retrieval_init({'retrieval_method': 'CAMP'}, b.upstream_config)
    roma_hashes = download_roma_weights(source)
    roma_module = importlib.import_module('Matching_Models.RoMa.demo.Roma_match')
    roma = roma_module.roma_outdoor(device='cpu',
        weights=source/'Matching_Models/RoMa/ckpt/roma_outdoor.pth',
        dinov2_weights=source/'Matching_Models/RoMa/ckpt/dinov2_vitl14_pretrain.pth')
    # DINO is stored in a plain list in the vendored encoder, outside modules().
    for model in [roma, *getattr(roma.encoder, 'dinov2_vitl14', [])]:
        model.cpu().float().eval()
        for layer in model.modules():
            if hasattr(layer, 'amp_dtype'):
                layer.amp_dtype = torch.float32
            if hasattr(layer, 'amp'):
                layer.amp = False
    for name, module in list(sys.modules.items()):
        if name.startswith('Matching_Models.RoMa.') and hasattr(module, 'XFORMERS_AVAILABLE'):
            module.XFORMERS_AVAILABLE = False
    b.methods.update(matching_method='Roma', matching_model=_CpuMatcher(roma))
    # Keep the original author matcher body; redirect just its model.match device.
    b.avl.run_pixel_match_anyvisloc = bind_upstream(b.avl.run_pixel_match_anyvisloc,
                                                  Roma_match=roma_module.Roma_match)
    original = parent['backend']
    for key, actual in dict(camp_checkpoint_sha256=file_hash(expected),
                            camp_state_sha256=b._state_hash(b.methods['retrieval_model']),
                            roma_state_sha256=b._state_hash(roma),
                            roma_checkpoint_sha256=roma_hashes).items():
        if original[key] != actual:
            raise ValueError(f'CPU model differs from parent campaign: {key}')
    for name, expected_hash in original['source_sha256'].items():
        if file_hash(source/name) != expected_hash:
            raise ValueError(f'Upstream source differs from GPU run: {name}')
    b.identity = dict(original, execution_device='cpu', precision='float32',
                      cpu_torch_version=str(torch.__version__), cpu_threads=torch.get_num_threads())
    b.identity.pop('cuda_execution', None)
    b.cache = OrderedDict()
    b.scratch = runtime_root/'cpu_localization_scratch'
    b.scratch.mkdir(parents=True, exist_ok=True)
    return b


def _case(row):
    return row['scene_id'], row['sample_id'], float(row['sigma_xy_m']), row['condition']


def run_cpu_completion(selection_path, output, runtime_root, *, checkpoint=None,
                       max_new_attempts=99, max_seconds=None, progress=print,
                       backend=None, encoder=None, sample_reader=read_sample,
                       reference_reader=load_reference, localizer=localize,
                       inverse_backend='torch'):
    """Resume by logical case, preserving GPU evidence and explicit CPU provenance."""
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
        raise ValueError('Parent selection/config/core source changed; CPU continuation refused')
    if inverse_backend not in ('torch', 'scipy_float64'):
        raise ValueError('Choose torch or scipy_float64 for inverse_backend')
    legacy = output/'cpu_completion'
    branch = legacy if inverse_backend == 'torch' else output/'cpu_completion_scipy_v1'
    directories = [output/'records']
    inherited = {}
    if branch != legacy and (legacy/'campaign.json').exists():
        old = load_verified(legacy/'campaign.json')
        if old['parent_campaign_sha256'] != file_hash(output/'campaign.json'):
            raise ValueError('Legacy CPU continuation has another GPU parent')
        inherited['cpu_completion'] = file_hash(legacy/'campaign.json')
        directories.append(legacy/'records')
    directories.append(branch/'records')
    rows, retry_errors = [], {}
    for directory in directories:
        for path in sorted(directory.glob('*.json')):
            row = load_verified(path)
            if directory == legacy/'records' and branch != legacy and row['campaign_id'] != digest(old):
                raise ValueError('Legacy CPU record belongs to another campaign')
            if row['label']['technical_error'] and directory == legacy/'records' and branch != legacy:
                retry_errors.setdefault(_case(row), []).append(row['attempt_id'])
                continue  # Keep failed evidence; retry its case only in the new numerical revision.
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
        emit(f'Retrying {len(retry_errors)} legacy technical case(s) in a new CPU branch; old error files retained')
    backend = backend or initialize_cpu_backend(runtime_root, parent, checkpoint)
    if inverse_backend == 'torch' and hasattr(backend, '_cpu_gp_inverse'):
        raise ValueError('Backend already uses the SciPy inverse; initialize a fresh backend for torch mode')
    if inverse_backend == 'scipy_float64':
        from .cpu_inverse import enable_cpu_gp_inverse
        if not hasattr(backend, '_cpu_gp_inverse'):
            backend._cpu_gp_inverse = enable_cpu_gp_inverse(backend, branch/'inverse_diagnostics')
        backend.identity['cpu_gp_inverse'] = backend._cpu_gp_inverse
    encoder = encoder or CpuEncoder(backend)
    frozen = manifest(stage='main', config=main_config(), references=parent['references'],
        encoder=parent['encoder'], localizer_settings=parent['localizer_settings'],
        backend=backend.identity, parent_campaign_sha256=file_hash(output/'campaign.json'),
        cpu_encoder=encoder.identity, adapter_source_sha256=file_hash(__file__),
        execution_device='cpu', precision='float32', mixed_execution=True,
        inverse_backend=inverse_backend, inherited_cpu_campaigns=inherited,
        parent_gpu_provenance=parent,
        limitation='CPU float32 is not bitwise equivalent to GPU AMP; analyze execution groups separately.')
    campaign = branch/'campaign.json'
    if campaign.exists():
        if load_verified(campaign) != frozen:
            raise ValueError('CPU continuation environment changed; use the original CPU environment')
    else:
        save_verified(campaign, frozen)
    cpu_id = digest(frozen)
    enable_mapped_rotation(backend, output, runtime_root/'cpu_rotation_buffers', progress=progress)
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
                    emit(f'CPU BEGIN {item["scene_id"]}/{item["sample_id"]} sigma={sigma:g} {condition}')
                    if sample is None:
                        sample = sample_reader(item['path'], main_config()['pose_convention'], main_config()['max_image_side'])
                        if sample['source_identity'] != item['source_identity']:
                            raise ValueError('Source frame changed')
                    if scene != item['scene_id']:
                        backend.release_reference()
                        reference = None
                        if backend.__class__ is CpuBackend:
                            hashes = cached_reference_identity(item['reference_json'], 'aerial',
                                Path(selection_path).parent/'reference_fingerprints')
                            if hashes != parent['references'][item['scene_id']]:
                                raise ValueError('Reference changed')
                        reference = reference_reader(item['reference_json'], 'aerial')
                        scene = item['scene_id']
                    seed = stable_seed(main_config()['seed'], scene, item['sample_id'], sigma, 'prior')
                    prior, prior_meta = make_prior(sample['xyz_enu'], sample['rotation'], sigma,
                                                   main_config()['profiles']['main'], seed)
                    query = query_from_prior(prior, sample, digest(parent['references'][scene]), condition)
                    row = dict(attempt_id=digest([cpu_id, *key]), campaign_id=cpu_id,
                        scene_id=scene, sample_id=item['sample_id'], split=item['split'], spatial_group=item['spatial_group'],
                        sigma_xy_m=sigma, condition=condition, prior_seed=seed, prior_metadata=prior_meta,
                        query=asdict(query), features=None, embedding=None, map_context=None, unsupported_reason=None,
                        execution=dict(device='cpu', precision='float32', campaign_id=cpu_id))
                    row['execution']['inverse_backend'] = inverse_backend
                    if key in retry_errors:
                        row['retry_of_technical_attempts'] = retry_errors[key]
                    smoke_seed = stable_seed(main_config()['seed'], scene, item['sample_id'], 'smoke')
                    try:
                        # Reuse invariant GPU features/assets for a partially finished paired case.
                        paired = next((r for k, r in known.items() if k[:3] == key[:3]), None)
                        with Profile() as feature_profile:
                            if paired is not None:
                                if paired['prior_metadata'] != prior_meta:
                                    raise ValueError('CPU prior differs from the saved GPU paired case')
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
                                        raise OSError('Could not save CPU map context')
                                    vector, meta = cached_embedding(encoder, patch, branch/'embeddings')
                                    descriptor = branch/'embeddings'/(meta['cache_key']+'.json')
                                    row.update(features=features, feature_metadata=metadata,
                                        map_context=str(image_path.relative_to(output)), map_context_sha256=file_hash(image_path),
                                        embedding=dict(path=str(descriptor.relative_to(output)), sha256=file_hash(descriptor),
                                                       dimension=len(vector), **meta))
                        row['feature_profile'] = feature_profile.result
                        image, _, _ = degrade(sample['rgb'], condition, main_config(), smoke_seed)
                        with Profile() as profile:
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
                    if label['technical_error']:
                        raise RuntimeError(f'CPU technical error saved at {path}: {prediction}')
                    known[key] = row
                    rows.append(row)
                    new_count += 1
                    emit(f'[{len(rows)}/{APPROVED_ATTEMPTS}] CPU inference saved; test outcomes hidden')
        validate_rows(rows, require_complete=True)
        dataset = output/('dataset-cpu-completed.json' if inverse_backend == 'torch'
                         else 'dataset-cpu-scipy-completed.json')
        payload = dict(protocol_id=frozen['protocol_id'], rows=rows, provenance=frozen,
                       selection_sha256=digest(selection))
        if dataset.exists():
            if load_verified(dataset) != payload:
                raise ValueError('Combined CPU/GPU dataset changed')
        else:
            save_verified(dataset, payload)
        return dict(complete=True, completed_attempts=len(rows), new_attempts=new_count, remaining=0, dataset=str(dataset))
    finally:
        backend.release_reference()
