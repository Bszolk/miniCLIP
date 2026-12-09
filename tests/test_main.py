import subprocess
import sys
from pathlib import Path


def test_main_loads_hydra_config(tmp_path):
    entry_point = Path(__file__).resolve().parents[1] / "main.py"
    result = subprocess.run(
        [sys.executable, str(entry_point), "--cfg", "job"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
