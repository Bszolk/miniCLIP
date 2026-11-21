from collections.abc import Sequence

from torch import Tensor, nn

from miniclip.models.blocks import ResidualBlock


class ImageTower(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        channels: Sequence[int] = (32, 64, 128, 256),
        blocks_per_stage: int = 2,
    ) -> None:
        super().__init__()
        self.feature_dim = channels[-1]
        self.input_conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                channels[0],
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(),
        )

        stages: list[nn.Module] = []
        current_channels = channels[0]
        for stage_index, width in enumerate(channels):
            stage_stride = 1 if stage_index == 0 else 2
            blocks = [
                ResidualBlock(current_channels, width, stride=stage_stride)
            ]
            current_channels = width
            blocks.extend(
                ResidualBlock(current_channels, width)
                for _ in range(blocks_per_stage - 1)
            )
            stages.append(nn.Sequential(*blocks))

        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(output_size=1)

    def forward(self, images: Tensor) -> Tensor:
        features = self.input_conv(images)
        features = self.stages(features)
        return self.pool(features).flatten(start_dim=1)
