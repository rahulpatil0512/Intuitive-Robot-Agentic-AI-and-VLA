"""Phase 5: idle-time measurement, the trimmed-copy settings. Synthetic data, no LeRobot needed."""
import json

import numpy as np
import pandas as pd
import pytest


def _fake_dataset(root, episodes):
    """episodes: list of (rest_before, moving, rest_after) frame counts at 10 fps."""
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    rows = []
    for ep, (a, m, b) in enumerate(episodes):
        rest = np.array([0, -90, 90, 60, 0, 1], dtype=np.float32)
        far = rest + np.array([30, 40, -40, 10, 5, 30], dtype=np.float32)
        traj = [rest] * a + [(rest + (far - rest) * np.sin(np.pi * i / max(1, m - 1))).astype(np.float32)
                             for i in range(m)] + [rest] * b
        for f, s in enumerate(traj):
            noise = np.zeros(6, dtype=np.float32)
            if f % 7 == 3:
                noise[1] = 0.3                     # a single encoder step at rest: not motion
            st = np.concatenate([s + noise, np.zeros(6, dtype=np.float32)])
            rows.append({"episode_index": ep, "frame_index": f, "task_index": 0,
                         "observation.state": st, "action": (s + noise)})
    pd.DataFrame(rows).to_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    (root / "meta" / "info.json").write_text(json.dumps({"fps": 10, "total_episodes": len(episodes)}))


def test_idle_table_finds_the_wait(tmp_path):
    from robot.tools.trim_dataset import idle_table, summary
    root = tmp_path / "ds"
    _fake_dataset(root, [(80, 50, 15), (20, 60, 5), (0, 40, 0)])
    rows = idle_table(root, threshold=1.0, keep_s=0.5)
    r0 = rows[0]
    # motion starts a frame or two after frame 80 (the sine starts at 0), ends ~2 frames before 130
    assert 7.9 <= r0["idle_start_s"] <= 8.3 and 1.4 <= r0["idle_end_s"] <= 1.8
    assert r0["keep_from"] == r0["first_motion"] - 5 and r0["keep_to"] == r0["last_motion"] + 5
    assert rows[2]["keep_from"] == 0                     # no rest before: nothing to keep
    s = summary(rows)
    assert s["frames_after"] < s["frames_before"] and s["without_motion"] == 0


def test_idle_table_ignores_single_encoder_steps(tmp_path):
    from robot.tools.trim_dataset import idle_table
    root = tmp_path / "ds"
    _fake_dataset(root, [(100, 0, 0)])                   # never moves, only the 0.3 jitter
    rows = idle_table(root, threshold=1.0)
    assert rows[0]["moves"] is False


def test_trimmed_dataset_settings(tmp_path, monkeypatch):
    from robot.tools import commands as main
    src = tmp_path / "rec" / "pills"
    (src / "meta").mkdir(parents=True)
    (src / "meta" / "info.json").write_text(json.dumps({"total_episodes": 48}))
    cfg = {"dataset": {"dir": str(tmp_path / "rec"), "name": "pills"},
           "trim": {"dir": str(tmp_path / "datasets")}}
    assert "trim-dataset" in main.use_trimmed_dataset(json.loads(json.dumps(cfg)))      # not made yet
    dst = tmp_path / "datasets" / "pills_trim"
    (dst / "meta").mkdir(parents=True)
    (dst / "meta" / "info.json").write_text(json.dumps({"total_episodes": 47}))
    assert "exclude_episodes" in main.use_trimmed_dataset(json.loads(json.dumps(cfg)))  # numbers would shift
    (dst / "meta" / "info.json").write_text(json.dumps({"total_episodes": 48}))
    c = json.loads(json.dumps(cfg))
    assert main.use_trimmed_dataset(c) == ""
    assert c["dataset"]["name"] == "pills_trim" and c["dataset"]["dir"] == str(dst.parent)


def test_trim_never_deletes(tmp_path):
    from robot.tools.trim_dataset import trim
    dst = tmp_path / "copy"
    dst.mkdir()
    with pytest.raises(FileExistsError):
        trim(tmp_path / "src", dst, "a/b", "a/c", [])
    dst.rmdir()
    (tmp_path / "copy_tmp").mkdir()
    (tmp_path / "copy_tmp" / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        trim(tmp_path / "src", dst, "a/b", "a/c", [])
    assert (tmp_path / "copy_tmp" / "keep.txt").exists()
