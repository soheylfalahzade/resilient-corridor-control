import shutil
from pathlib import Path
import pytest

from rcc.experiments import run_smoke


@pytest.mark.sumo
def test_sumo_smoke_runs_end_to_end(tmp_path: Path):
    if shutil.which("sumo") is None or shutil.which("netconvert") is None:
        pytest.skip("SUMO binaries unavailable")
    summary = run_smoke(tmp_path / "smoke")
    assert summary["smoke_rows"] == 2
    assert (tmp_path / "smoke" / "smoke_runs.csv").is_file()
