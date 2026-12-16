from pathlib import Path

import hydra
import lightning as L
import pandas as pd
from hydra.utils import instantiate
from omegaconf import DictConfig

from miniclip.evaluation.qualitative import save_examples


@hydra.main(version_base="1.3", config_path="conf", config_name="evaluate")
def main(config: DictConfig) -> None:
    checkpoint = Path(config.checkpoint)

    L.seed_everything(config.seed, workers=True)
    data = instantiate(config.data)
    data.setup("validate" if config.split == "val" else "test")
    loader = data.val_dataloader() if config.split == "val" else data.test_dataloader()

    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    retrieval = instantiate(
        config.callbacks.retrieval, keep_embeddings=config.num_samples > 0
    )
    trainer = instantiate(
        config.trainer, callbacks=[retrieval], logger=False, enable_checkpointing=False
    )

    metrics = trainer.validate(
        instantiate(config.training),
        dataloaders=loader,
        ckpt_path=str(checkpoint),
        verbose=False,
    )[0]
    row = {"split": config.split, "checkpoint": str(checkpoint)}
    row.update({name.removeprefix("val/"): value for name, value in metrics.items()})
    pd.DataFrame([row]).to_csv(output / "metrics.csv", index=False)

    if retrieval.gallery is not None:
        save_examples(
            **retrieval.gallery,
            dataset=loader.dataset,
            output=output,
            num_samples=config.num_samples,
            top_k=config.top_k,
            seed=config.sample_seed,
        )
    print(f"Saved {config.split} evaluation to {output}")


if __name__ == "__main__":
    main()
