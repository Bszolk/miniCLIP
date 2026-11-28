import torch
from torch import Tensor, nn


class TextTower(nn.Module):
    def __init__(
        self,
        vocab_size: int = 30522,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 3,
        ff_dim: int = 512,
        max_seq_len: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.feature_dim = embed_dim

        self.token_embedding = nn.Embedding(
            vocab_size, embed_dim, padding_idx=0
        )
        self.position_embedding = nn.Embedding(max_seq_len, embed_dim)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor | None = None
    ) -> Tensor:
        _, seq_len = input_ids.shape

        # Fallback
        if attention_mask is None:
            attention_mask = (input_ids != 0).long()

        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.dropout(x)

        key_padding_mask = attention_mask == 0
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        x = self.norm(x)

        # Mean Pooling 
        mask = attention_mask.unsqueeze(-1).type_as(x)  # [B, seq_len, 1]
        return (x * mask).sum(dim=1) / mask.sum(dim=1)