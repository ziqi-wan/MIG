import unittest
import torch

from mig_core.linear import MIGLinear, merge_linear


def _check_linear(module_cls, merge_fn=None):
    torch.manual_seed(42)
    original = torch.nn.Linear(5, 7, bias=True)
    baseline = torch.nn.Linear(5, 7, bias=True)
    baseline.load_state_dict(original.state_dict())
    selected = [1, 3, 6]
    mig = module_cls(original, selected)
    x = torch.randn(2, 4, 5, requires_grad=True)
    with torch.no_grad():
        ref = baseline(x)
        got = mig(x)
    assert got.shape == ref.shape
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-6)
    loss = mig(x).sum()
    loss.backward()
    assert mig.active.weight.grad is not None
    assert mig.active.weight.grad.abs().sum().item() > 0
    assert mig.frozen.weight.grad is None
    with torch.no_grad():
        merged_weight = baseline.weight.detach().clone()
        merged_weight[selected] = mig.active.weight.detach()
        manual = torch.nn.functional.linear(x.detach(), merged_weight, baseline.bias.detach())
        assert torch.allclose(mig(x.detach()), manual, atol=1e-6, rtol=1e-6)
        if merge_fn is not None:
            merged = merge_fn(mig)
            assert isinstance(merged, torch.nn.Linear)
            assert torch.allclose(merged.weight, merged_weight, atol=1e-6, rtol=1e-6)
            assert torch.allclose(merged(x.detach()), mig(x.detach()), atol=1e-6, rtol=1e-6)
    state = mig.state_dict()
    clone = module_cls(baseline, selected)
    clone.load_state_dict(state)
    assert torch.allclose(clone(x.detach()), mig(x.detach()), atol=1e-6, rtol=1e-6)


class SparseLinearTests(unittest.TestCase):
    def test_mig_linear_cpu(self):
        _check_linear(MIGLinear, merge_linear)
