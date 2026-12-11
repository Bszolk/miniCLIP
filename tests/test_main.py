import subprocess
import sys
from pathlib import Path


def test_main_runs_fast_dev_run(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    entry_point = repo_root / "main.py"
    result = subprocess.run(
        [
            sys.executable,
            str(entry_point),
            f"data.images_dir={repo_root / 'data/sample/images'}",
            f"data.captions_file={repo_root / 'data/sample/captions.csv'}",
            "trainer.accelerator=cpu",
            "+trainer.fast_dev_run=true",
            f"hydra.run.dir={tmp_path / 'run'}",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
