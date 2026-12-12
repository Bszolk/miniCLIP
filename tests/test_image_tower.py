import pytest
import torch

from miniclip.models.image_tower import ImageTower


@pytest.mark.parametrize("image_size", [(32, 32), (40, 48)])
def test_image_tower_output_shape(image_size: tuple[int, int]) -> None:
    model = ImageTower(in_channels=3, channels=[8, 16, 32], blocks_per_stage=2)
    model.eval()
    images = torch.randn(2, 3, *image_size)

    output = model(images)

    assert output.shape == (2, 32)
    assert torch.isfinite(output).all()
    