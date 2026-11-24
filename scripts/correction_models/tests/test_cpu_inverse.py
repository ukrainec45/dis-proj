from types import SimpleNamespace

import numpy as np
import pytest

from scripts.correction_models.artifacts import load_verified
from scripts.correction_models.runtime_adapters.cpu_inverse import checked_inverse, enable_cpu_gp_inverse


def test_batched_scipy_inverse_preserves_shape_dtype_and_checks_residual():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(2, 12, 12)).astype(np.float32)
    matrix = x@x.transpose(0, 2, 1)+np.eye(12, dtype=np.float32)*.1
    original = matrix.copy()
    actual, stats = checked_inverse(matrix)
    expected = np.linalg.inv(matrix.astype(np.float64)).astype(np.float32)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(matrix, original)
    assert actual.dtype == matrix.dtype and actual.shape == matrix.shape
    assert stats['max_backward_error'] < 1e-5


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_nonfinite_input_is_rejected_without_repair(value):
    matrix = np.eye(4, dtype=np.float32)
    matrix[0, 0] = value
    with pytest.raises(FloatingPointError, match='non-finite'):
        checked_inverse(matrix)


def test_singular_input_is_not_replaced_with_pseudoinverse():
    with pytest.raises(np.linalg.LinAlgError):
        checked_inverse(np.zeros((3, 3), dtype=np.float32))


def test_gp_hook_is_scoped_and_records_numerical_evidence(tmp_path):
    class Tensor:
        device = SimpleNamespace(type='cpu')
        def __init__(self, x):
            self.x, self.dtype = x, x.dtype
        def detach(self): return self
        def numpy(self): return self.x
        def to(self, *, dtype): return Tensor(self.x.astype(dtype))
    def broken(*args):
        raise RuntimeError('synthetic torch LU failure')
    fake_torch = SimpleNamespace(linalg=SimpleNamespace(inv=broken), from_numpy=Tensor)
    class GP:
        def forward(self, x):
            return torch.linalg.inv(x)  # injected into the cloned globals, never the global torch module
    gp = GP()
    model = SimpleNamespace(modules=lambda: [gp])
    backend = SimpleNamespace(torch=fake_torch, methods={'matching_model': model})
    info = enable_cpu_gp_inverse(backend, tmp_path)
    assert info['gp_modules'] == 1
    result = gp.forward(Tensor(np.eye(3, dtype=np.float32)))
    np.testing.assert_array_equal(result.x, np.eye(3))
    assert fake_torch.linalg.inv is broken
    records = list(tmp_path.glob('*.json'))
    assert len(records) == 1 and load_verified(records[0])['status'] == 'success'
    with pytest.raises(FloatingPointError):
        gp.forward(Tensor(np.full((3, 3), np.nan, dtype=np.float32)))
    assert len(list(tmp_path.glob('*.npy'))) == 1
