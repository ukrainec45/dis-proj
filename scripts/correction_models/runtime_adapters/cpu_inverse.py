"""Scoped RoMa GP inverse on CPU through SciPy, with finite/residual checks.

This changes numerical execution (float64 inverse, cast to the input dtype),
not kernel parameters. It is a separate, explicitly identified CPU revision.
No global torch.linalg monkeypatch, jitter, NaN replacement or pseudoinverse.
"""
from pathlib import Path
from types import MethodType
import uuid

import numpy as np
from scipy.linalg import inv

from scripts.visibility_localization.backend import bind_upstream
from scripts.visibility_localization.core import file_hash
from ..artifacts import save_verified


def checked_inverse(array):
    array = np.asarray(array)
    if array.dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('GP inverse expects float32/float64')
    if array.ndim < 2 or array.shape[-1] != array.shape[-2] or array.shape[-1] == 0:
        raise ValueError('GP inverse expects nonempty square matrices')
    if not np.isfinite(array).all():
        raise FloatingPointError(f'GP inverse input is non-finite: '
                                 f'NaN={int(np.isnan(array).sum())}, Inf={int(np.isinf(array).sum())}')
    size = array.shape[-1]
    result = np.empty_like(array)
    residuals = []
    for matrix, target in zip(array.reshape(-1, size, size), result.reshape(-1, size, size)):
        source = np.asarray(matrix, dtype=np.float64)
        computed = inv(source, check_finite=True)
        with np.errstate(over='ignore', invalid='ignore'):
            target[...] = computed
        if not np.isfinite(target).all():
            raise FloatingPointError('GP inverse cannot be represented finitely in the input dtype')
        restored = np.asarray(target, dtype=np.float64)
        residual = np.linalg.norm(source@restored-np.eye(size), ord=np.inf)
        denominator = np.linalg.norm(source, ord=np.inf)*np.linalg.norm(restored, ord=np.inf)+1.
        backward_error = float(residual/denominator)
        if not np.isfinite(backward_error) or backward_error > 1e-5:
            raise FloatingPointError(f'GP inverse residual check failed: {backward_error}')
        residuals.append(backward_error)
    return result, dict(shape=list(array.shape), input_dtype=str(array.dtype),
                        inverse_dtype='float64', max_backward_error=max(residuals))


class _Linalg:
    def __init__(self, torch, evidence):
        self.torch, self.evidence = torch, Path(evidence)

    def __getattr__(self, name):
        return getattr(self.torch.linalg, name)

    def inv(self, tensor, **kwargs):
        if tensor.device.type != 'cpu' or kwargs:
            raise ValueError('Scoped CPU GP inverse only supports CPU inputs without extra arguments')
        array = tensor.detach().numpy()
        attempt = uuid.uuid4().hex
        try:
            result, stats = checked_inverse(array)
        except Exception as error:
            self.evidence.mkdir(parents=True, exist_ok=True)
            matrix_path = self.evidence/(attempt+'.npy')
            np.save(matrix_path, array, allow_pickle=False)
            save_verified(self.evidence/(attempt+'.json'), dict(status='failed', shape=list(array.shape),
                dtype=str(array.dtype), finite=bool(np.isfinite(array).all()), matrix=matrix_path.name,
                exception_type=type(error).__name__, exception=str(error)))
            raise
        save_verified(self.evidence/(attempt+'.json'), dict(status='success', **stats))
        return self.torch.from_numpy(result).to(dtype=tensor.dtype)


class _Torch:
    def __init__(self, torch, evidence):
        self.original = torch
        self.linalg = _Linalg(torch, evidence)

    def __getattr__(self, name):
        return getattr(self.original, name)


def enable_cpu_gp_inverse(backend, evidence):
    proxy = _Torch(backend.torch, evidence)
    wrapped = backend.methods['matching_model']
    model = getattr(wrapped, 'model', wrapped)
    count = 0
    for module in model.modules():
        if module.__class__.__name__ == 'GP':
            original = module.forward.__func__
            names = original.__code__.co_names
            if 'linalg' not in names or 'inv' not in names:
                raise ValueError('Unexpected RoMa GP implementation; inverse adapter refused')
            module.forward = MethodType(bind_upstream(original, torch=proxy), module)
            count += 1
    if not count:
        raise ValueError('No RoMa GP inverse was found; adapter refused')
    return dict(backend='scipy_float64', output_dtype='input dtype', finite_check=True,
                residual_check=True, gp_modules=count, source_sha256=file_hash(__file__))
