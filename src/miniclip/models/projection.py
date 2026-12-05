from collections.abc import Callable, Sequence

import torch.nn.functional as F
from torch import Tensor, nn

ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


class ProjectionHead(nn.Module):
    def __init__(
        self,
        in_dim: int,
        dims: Sequence[int],
        activation: str | Callable[[], nn.Module] = "gelu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not dims:
            raise ValueError("dims must contain at least one output dimension")

        self.in_dim = in_dim
        self.out_dim = dims[-1]
        act_factory = self._resolve_activation(activation)

        layers: list[nn.Module] = []
        current_dim = in_dim
        for i, next_dim in enumerate(dims):
            is_last = i == len(dims) - 1
            layers.append(nn.Linear(current_dim, next_dim, bias=False)) # in oryginal clip bias=false
            if not is_last:
                layers.append(act_factory())
                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))
            current_dim = next_dim

        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return F.normalize(self.net(x), dim=-1)

    @staticmethod
    def _resolve_activation(
        activation: str | Callable[[], nn.Module],
    ) -> Callable[[], nn.Module]:
        if callable(activation):
            return activation
        key = activation.lower()
        if key not in ACTIVATIONS:
            raise ValueError(
                f"Unknown activation '{activation}'. Supported: {list(ACTIVATIONS)}"
            )
        return ACTIVATIONS[key]