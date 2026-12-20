from pathlib import Path
import subprocess

from PIL import Image

from src.s02_index_grids import (
    parse_srt,
    detect_shots,
    group_dialogue_beats,
    render_contact_sheets,
    run_index_grids,
)


def _make_multiscene_video(path: Path) -> Path:
    """Create a 9s video with 3 visually distinct 3s scenes for PySceneDetect."""
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "color=c=navy:s=640x360:r=24:d=3",
        "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:d=3",
        "-f", "lavfi", "-i", "color=c=darkred:s=640x360:r=24:d=3",
        "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
        "-map", "[v]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return path


def test_parse_srt_and_no_mid_sentence_splits(tmp_path: Path):
    srt = tmp_path / "subs.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:04,500\n<i>Lester</i>, have you been a bad boy?\n\n"
        "2\n00:00:04,700 --> 00:00:08,000\nAw geez, no!\n\n"
        "3\n00:00:12,000 --> 00:00:16,000\nThere are no saints in the animal kingdom.\n",
        encoding="utf-8",
    )
    cues = parse_srt(srt)
    assert len(cues) == 3
    assert cues[0].text == "Lester, have you been a bad boy?"
    assert cues[0].start_sec == 1.0

    # Even if max_beat_sec=6.0, cue 1+2 gap is only 0.2s (<0.6s), so they must stay together!
    from src.models import ShotInfo
    shots = [
        ShotInfo(shot_id=1, start_sec=0.0, end_sec=3.0, duration_sec=3.0),
        ShotInfo(shot_id=2, start_sec=3.0, end_sec=9.0, duration_sec=6.0),
        ShotInfo(shot_id=3, start_sec=9.0, end_sec=18.0, duration_sec=9.0),
    ]
    beats = group_dialogue_beats(shots, cues, total_duration_sec=18.0, min_gap_sec=0.6, max_beat_sec=6.0)
    assert len(beats) >= 2
    # Check NO beat boundary cuts strictly inside any cue
    for b in beats:
        for c in cues:
            assert not (c.start_sec < b.start_sec < c.end_sec), f"Beat {b.beat_id} starts mid-cue {c.index}"
            assert not (c.start_sec < b.end_sec < c.end_sec), f"Beat {b.beat_id} ends mid-cue {c.index}"


def test_detect_shots_and_render_pillow_contact_sheets(tmp_path: Path):
    mp4 = _make_multiscene_video(tmp_path / "scenes.mp4")
    srt = tmp_path / "scenes.srt"
    srt.write_text(
        "1\n00:00:00,500 --> 00:00:02,500\nOpening cold snowy shot.\n\n"
        "2\n00:00:06,500 --> 00:00:08,500\nBloody crimson climax.\n",
        encoding="utf-8",
    )
    shots, beats, grids = run_index_grids(mp4, srt, tmp_path / "out")
    assert len(shots) >= 2
    assert len(beats) >= 1
    assert len(grids) >= 1
    grid_img = Image.open(grids[0])
    assert grid_img.width > 0 and grid_img.height > 0
    assert (tmp_path / "out" / "scene_blocks.json").exists()
