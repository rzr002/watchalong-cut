import json
from pathlib import Path
import subprocess
import time

import pytest
import yaml

from src.s01_ingest import probe_media


def _create_realistic_e2e_episode(path: Path, duration: float = 24.0) -> Path:
    """Create a 24s multi-scene 5.1 MKV simulating Fargo S1E1 beats (cold snow -> dialogue -> bloody scene -> police)."""
    srt = path.with_suffix(".tmp.srt")
    srt.write_text(
        "1\n00:00:00,800 --> 00:00:05,200\nThis is a true story. At the request of the survivors.\n\n"
        "2\n00:00:06,200 --> 00:00:11,200\nAw geez Lester, you got blood on your nose at the hospital!\n\n"
        "3\n00:00:14,500 --> 00:00:18,000\nIs this what you want? Yes.\n\n"
        "4\n00:00:19,500 --> 00:00:23,200\nDuluth police traffic stop, step out of the car.\n",
        encoding="utf-8",
    )
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "color=c=white:s=1280x720:r=24:d=6",
        "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=24:d=6",
        "-f", "lavfi", "-i", "color=c=darkred:s=1280x720:r=24:d=6",
        "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=24:d=6",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration}",
        "-f", "srt", "-i", str(srt),
        "-filter_complex", "[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0[v]",
        "-map", "[v]",
        "-map", "4:a",
        "-map", "5:s",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ac", "6", "-channel_layout", "5.1(side)",
        "-c:s", "srt",
        str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    srt.unlink(missing_ok=True)
    return path


def test_full_cli_e2e_and_single_segment_rerender(tmp_path: Path):
    project_root = Path(__file__).resolve().parent.parent
    base_spec = yaml.safe_load((project_root / "episode_spec.yaml").read_text(encoding="utf-8"))
    mkv = _create_realistic_e2e_episode(tmp_path / "fargo_test.mkv", duration=24.0)
    base_spec["episode"]["input_video"] = str(mkv)
    spec_path = tmp_path / "test_spec.yaml"
    spec_path.write_text(yaml.safe_dump(base_spec, allow_unicode=True), encoding="utf-8")

    work_dir = tmp_path / "work"
    out_mp4 = tmp_path / "outputs" / "e2e_final.mp4"

    cmd_run = [
        "uv", "run", "python", "run_episode.py",
        "--spec", str(spec_path),
        "--slice-end", "00:00:22",
        "--work-dir", str(work_dir),
        "--output-mp4", str(out_mp4),
        "--mock-ai",
        "--tts-engine", "silent_stub",
        "--offline",
    ]
    res = subprocess.run(cmd_run, cwd=project_root, capture_output=True, text=True)
    assert res.returncode == 0, f"CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert out_mp4.exists()
    assert (work_dir / "review.html").exists()
    assert (work_dir / "edit_plan.json").exists()

    p_out = probe_media(out_mp4)
    assert p_out.width == 1920
    assert p_out.height == 1080
    assert p_out.fps == pytest.approx(30.0, abs=0.5)
    assert p_out.audio_channels == 2
    assert p_out.duration_sec >= 8.0

    # Test single-segment re-render CLI command
    plan_data = json.loads((work_dir / "edit_plan.json").read_text(encoding="utf-8"))
    first_seg_id = plan_data["segments"][0]["seg_id"]

    t0 = time.monotonic()
    cmd_rerender = [
        "uv", "run", "python", "run_episode.py",
        "--spec", str(spec_path),
        "--work-dir", str(work_dir),
        "--output-mp4", str(out_mp4),
        "--rerender-seg", first_seg_id,
    ]
    res2 = subprocess.run(cmd_rerender, cwd=project_root, capture_output=True, text=True)
    elapsed = time.monotonic() - t0
    assert res2.returncode == 0, f"Rerender CLI failed:\nSTDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}"
    assert elapsed < 15.0
    assert '"rendered": 1' in res2.stdout or "'rendered': 1" in res2.stdout
