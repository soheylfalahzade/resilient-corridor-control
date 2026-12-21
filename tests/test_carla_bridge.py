from pathlib import Path
from rcc.carla_bridge import sync_carla_reports


def test_carla_bridge_handles_missing_dir_and_live_dir(tmp_path: Path):
    res_miss = sync_carla_reports(tmp_path / "nonexistent")
    assert not res_miss["bridge_available"]
    assert "busy_Fog" in res_miss["e16_d_cells"]

    fake = tmp_path / "bridge"
    fake.mkdir()
    (fake / "REPORT_E16_D.md").write_text(
        "## light / Fog (n=6)\n- cnt_recall: mean 0.811 (min 0.7, max 0.9)\n",
        encoding="utf-8",
    )
    res_ok = sync_carla_reports(fake, out_json=tmp_path / "sync.json")
    assert res_ok["bridge_available"]
    assert res_ok["e16_d_cells"]["light_Fog"]["recall"] == 0.811
    assert (tmp_path / "sync.json").is_file()
