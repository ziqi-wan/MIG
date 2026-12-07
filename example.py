"""CPU wiring example using synthetic calibration scores, with no saved row indices."""
import numpy as np
import torch
from torch import nn

from mig_core.linear import MIGLinear, merge_linear
from mig_core.selection import fuse_modal_scores, select_rows


def main():
    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    # Stand-ins for two modalities' aggregated [layer, output row] magnitudes.
    text_base, image_text_base, text_ctx, image_text_ctx = rng.random((4, 1, 40))
    base = fuse_modal_scores(text_base, image_text_base, 0.5, 0.5)
    context = fuse_modal_scores(text_ctx, image_text_ctx, 0.5, 0.5)
    counts = np.full(base.shape, 8)
    rows = select_rows(base, context, counts, counts, quota=10)

    model = nn.Sequential(nn.Linear(12, 40), nn.Linear(40, 3))
    x = torch.randn(5, 12)
    original = model(x).detach()
    model.requires_grad_(False)
    model[0] = MIGLinear(model[0], rows[0])
    torch.testing.assert_close(model(x), original)
    frozen_before = model[0].frozen.weight.detach().clone()
    active_before = model[0].active.weight.detach().clone()

    optimizer = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
    model(x).square().mean().backward()
    optimizer.step()
    torch.testing.assert_close(model[0].frozen.weight, frozen_before, rtol=0, atol=0)
    assert not torch.equal(model[0].active.weight, active_before)
    adapted = model(x).detach()
    model[0] = merge_linear(model[0])
    torch.testing.assert_close(model(x), adapted)
    print(f'{len(rows[0])} of 40 output rows updated; dense merge verified.')


if __name__ == '__main__':
    main()
