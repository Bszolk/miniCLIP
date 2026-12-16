from collections.abc import Sequence
from math import ceil
from pathlib import Path
from random import Random
from textwrap import fill

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from PIL import Image
from torch import Tensor

from miniclip.data.dataset import ImageTextDataset


def _show_image(ax: Axes, path: Path, marker: str = "") -> None:
    with Image.open(path) as image:
        ax.imshow(image.convert("RGB"))
    if marker:
        ax.set_title(marker, fontsize="small")
    ax.set_axis_off()


def save_examples(
    image_embeddings: Tensor,
    text_embeddings: Tensor,
    image_ids: Sequence[str],
    caption_image_ids: Sequence[str],
    dataset: ImageTextDataset,
    output: Path,
    num_samples: int,
    top_k: int,
    seed: int,
) -> None:
    if dataset.df["image"].astype(str).tolist() != list(caption_image_ids):
        raise ValueError("Caption rows are out of order")

    captions = dataset.df["caption"].astype(str).tolist()
    scores = image_embeddings @ text_embeddings.T
    rng = Random(seed)
    images = rng.sample(range(len(image_ids)), min(num_samples, len(image_ids)))
    texts = rng.sample(range(len(captions)), min(num_samples, len(captions)))

    for n, img_idx in enumerate(images, 1):
        query = image_ids[img_idx]
        ranked = scores[img_idx].argsort(descending=True)[:top_k].tolist()
        lines = []
        for j in ranked:
            marker = "[target] " if caption_image_ids[j] == query else ""
            lines.append(fill(marker + captions[j], 75))
        for j, target in enumerate(caption_image_ids):
            if target == query and j not in ranked:
                lines.append(fill(f"[target outside top {top_k}] {captions[j]}", 75))

        fig = Figure(figsize=(12, 6))
        image_ax, text_ax = fig.subplots(1, 2)
        _show_image(image_ax, dataset.images_dir / query)
        text_ax.set_axis_off()
        text_ax.text(0, 0.5, "\n\n".join(lines), va="center", parse_math=False)
        fig.savefig(output / f"image_to_text_{n:02}.png", bbox_inches="tight")

    for n, j in enumerate(texts, 1):
        target = caption_image_ids[j]
        ranked = scores[:, j].argsort(descending=True)[:top_k].tolist()
        results = [image_ids[i] for i in ranked]
        if target not in results:
            results.append(target)

        cols = min(4, len(results))
        rows = ceil(len(results) / cols)
        fig = Figure(figsize=(4 * cols, 4 * rows), layout="constrained")
        fig.suptitle(fill(captions[j], 30 * cols), parse_math=False)
        axes = fig.subplots(rows, cols, squeeze=False).flatten()
        for i, image_id in enumerate(results):
            marker = ""
            if image_id == target:
                marker = (
                    "[target]" if i < len(ranked) else f"[target outside top {top_k}]"
                )
            _show_image(axes[i], dataset.images_dir / image_id, marker)
        for ax in axes[len(results) :]:
            ax.set_axis_off()
        fig.savefig(output / f"text_to_image_{n:02}.png", bbox_inches="tight")
