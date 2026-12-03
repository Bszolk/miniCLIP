import torch

from miniclip.models.text_tower import TextTower


def test_text_tower_output_shape() -> None:
    model = TextTower(vocab_size=30522, embed_dim=128)
    model.eval()

    input_ids = torch.randint(1, 30522, (4, 32)) # no padding
    attention_mask = torch.ones((4, 32), dtype=torch.long)

    output = model(input_ids, attention_mask)

    assert output.shape == (4, 128)


def test_text_tower_fallback_mask() -> None:
    model = TextTower(vocab_size=30522, embed_dim=128)
    model.eval()

    # Padding without mask
    input_ids = torch.tensor(
        [
            [101, 3899, 102, 0, 0],
            [101, 1037, 2829, 4937, 102],
        ]
    )

    output_without_mask = model(input_ids)
    expected_mask = (input_ids != 0).long()
    output_with_mask = model(input_ids, expected_mask)

    assert output_without_mask.shape == (2, 128)
    assert torch.allclose(output_without_mask, output_with_mask)


def test_text_tower_ignores_padding_tokens() -> None:
    model = TextTower(vocab_size=30522, embed_dim=128)
    model.eval()

    # Same tensors, but one is padded and the other is not
    short_ids = torch.tensor([[100, 500, 1000]])
    padded_ids = torch.tensor([[100, 500, 1000, 0, 0, 0]])
    padded_mask = torch.tensor([[1, 1, 1, 0, 0, 0]])

    out_short = model(short_ids)
    out_padded = model(padded_ids, padded_mask)

    assert torch.allclose(out_short, out_padded, atol=1e-6)
