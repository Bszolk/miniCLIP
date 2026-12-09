import pytest
import torch

from miniclip.models.projection import ProjectionHead


@pytest.mark.parametrize("dims", [[32, 16], [48, 32, 16]])
def test_projection_head_shape_and_l2_norm(dims: list[int]) -> None:
    proj = ProjectionHead(in_dim=64, dims=dims)
    x = torch.randn(4, 64)

    out = proj(x)

    assert proj.out_dim == dims[-1]
    assert out.shape == (4, dims[-1])
    norms = out.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(4), atol=1e-5)


@pytest.mark.parametrize("dims", [[32, 16], [48, 32, 16]])
def test_projection_head_backward(dims: list[int]) -> None:
    proj = ProjectionHead(in_dim=64, dims=dims, dropout=0.1)
    x = torch.randn(2, 64, requires_grad=True)

    loss = proj(x).sum()
    loss.backward()

    assert x.grad is not None
    assert all(p.grad is not None for p in proj.parameters())
