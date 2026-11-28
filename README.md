# MiniCLIP

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
uv sync
```

Creates `.venv` and installs the package and its runtime and development dependencies.
Dependencies are declared in `pyproject.toml` and locked in `uv.lock`.

## Hydra

Hydra manages experiment configuration. [`conf/config.yaml`](conf/config.yaml)
selects the default config groups. Use `make run` to run with the defaults, or
pass overrides to `uv run python main.py`.

```sh
make run
uv run python main.py loss.temperature=0.1
```
