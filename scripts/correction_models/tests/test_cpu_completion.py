"""CPU continuation orchestration with synthetic models; not a real RoMa run."""
from types import SimpleNamespace
import pytest

from scripts.correction_models.artifacts import save_verified, load_verified
from scripts.correction_models.campaign import run_collection
from scripts.correction_models.config import main_config
from scripts.correction_models.runtime_adapters.cpu_completion import run_cpu_completion, _CpuMatcher
from .conftest import fake_reader, FakeEncoder


def test_cpu_matcher_overrides_author_cuda_argument():
    calls = []
    model = SimpleNamespace(match=lambda *args, **kwargs: calls.append(kwargs['device']),
                            sample=lambda: 'delegated')
    cpu = _CpuMatcher(model)
    cpu.match('a', 'b', device='cuda')
    assert calls == ['cpu'] and cpu.sample() == 'delegated'


def test_cpu_completion_preserves_gpu_records_and_resumes_missing_cases(tmp_path, selection, reference, monkeypatch):
    import scripts.correction_models.runtime_adapters.cpu_completion as module
    monkeypatch.setattr(module, 'enable_mapped_rotation', lambda *args, **kwargs: None)
    source = tmp_path/'selection.json'
    save_verified(source, selection)
    backend = SimpleNamespace(config=main_config(), identity={'synthetic': True},
                              release_reference=lambda: None)
    encoder = FakeEncoder()
    calls = []
    def localizer(*args):
        calls.append(True)
        return dict(accepted=False, status='inference_complete', pred_xyz_enu=None)
    output = tmp_path/'output'
    run_collection(source, backend, output, max_new_attempts=2, progress=None,
        sample_reader=fake_reader, reference_reader=lambda *args: reference,
        reference_fingerprint=lambda *args: {'fixture': 'map'}, localizer=localizer, encoder=encoder)
    before = {p: p.read_bytes() for p in (output/'records').glob('*.json')}
    before[output/'campaign.json'] = (output/'campaign.json').read_bytes()
    kwargs = dict(backend=backend, encoder=encoder, sample_reader=fake_reader,
                  reference_reader=lambda *args: reference, localizer=localizer, progress=None)
    result = run_cpu_completion(source, output, tmp_path/'runtime', max_new_attempts=1, **kwargs)
    assert result['completed_attempts'] == 3 and result['new_attempts'] == 1
    cpu_rows = [load_verified(p) for p in (output/'cpu_completion/records').glob('*.json')]
    assert len(cpu_rows) == 1 and cpu_rows[0]['condition'] == 'smoke_extreme'
    assert cpu_rows[0]['execution']['device'] == 'cpu'
    assert encoder.calls == 1  # GPU paired descriptor reused, no CPU recomputation for this prior.
    assert all(p.read_bytes() == data for p, data in before.items())
    assert not (output/'dataset-cpu-completed.json').exists()
    resumed = run_cpu_completion(source, output, tmp_path/'runtime', max_new_attempts=1, **kwargs)
    assert resumed['completed_attempts'] == 4 and len(calls) == 4
    assert all(p.read_bytes() == data for p, data in before.items())
    def fail(*args):
        raise RuntimeError('Pivots given to lu_solve must all be greater or equal to 1')
    with pytest.raises(RuntimeError, match='CPU technical error saved'):
        run_cpu_completion(source, output, tmp_path/'runtime', max_new_attempts=1,
                           **dict(kwargs, localizer=fail))
    legacy = output/'cpu_completion'
    legacy_bytes = {p: p.read_bytes() for p in legacy.rglob('*') if p.is_file()}
    failed = next(load_verified(p) for p in (legacy/'records').glob('*.json')
                  if load_verified(p)['label']['technical_error'])
    import scripts.correction_models.runtime_adapters.cpu_inverse as inverse
    monkeypatch.setattr(inverse, 'enable_cpu_gp_inverse', lambda *args: {'backend': 'synthetic scipy'})
    result = run_cpu_completion(source, output, tmp_path/'runtime', max_new_attempts=1,
                                inverse_backend='scipy_float64', **kwargs)
    assert result['completed_attempts'] == 5 and result['new_attempts'] == 1
    retried = load_verified(next((output/'cpu_completion_scipy_v1/records').glob('*.json')))
    assert retried['retry_of_technical_attempts'] == [failed['attempt_id']]
    assert retried['execution']['inverse_backend'] == 'scipy_float64'
    assert all(p.read_bytes() == data for p, data in legacy_bytes.items())
    assert all(p.read_bytes() == data for p, data in before.items())
