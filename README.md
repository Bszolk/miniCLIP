# MiniCLIP

MiniCLIP trains image and text encoders to retrieve captions for an image and
images for a caption.

The [baseline notebook](notebooks/miniclip-baseline.ipynb) contains the baseline
model training and test-set evaluation performed on Kaggle using Flickr8k dataset.

## Quick start

Install Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
From the repository root, install the dependencies and train on the small
[sample dataset](data/sample) to check your setup.

```sh
uv sync
make run
```

## Train on Flickr8k

Replace the paths below with actual paths to Flickr8k dataset. Hydra lets you override
the [default configuration](conf/config.yaml) from the command line.

```sh
uv run python main.py \
  data.images_dir=/path/to/Flickr8k/Images \
  data.captions_file=/path/to/Flickr8k/captions.txt \
  data.batch_size=64 \
  hydra.run.dir=outputs/flickr8k
```

The best checkpoint by validation image-to-text Recall@10 is saved in
`outputs/flickr8k/checkpoints/`.

## Evaluate a checkpoint

Replace the example checkpoint filename with the one from your run. Use the same dataset, split seed, batch size
and model settings as during training.

```sh
uv run python evaluate.py \
  'checkpoint="outputs/flickr8k/checkpoints/epoch=9-step=100.ckpt"' \
  data.images_dir=/path/to/Flickr8k/Images \
  data.captions_file=/path/to/Flickr8k/captions.txt \
  data.batch_size=64 \
  split=test \
  output_dir=outputs/eval
```

Use `split=val` for validation. The script writes loss and retrieval metrics to
`outputs/eval/metrics.csv` and generates few examples of text-to-image and image-to-text retrieval. Set `num_samples=0` for metrics only.
