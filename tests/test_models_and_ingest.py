from pathlib import Path
import subprocess

import pytest

from src.models import (
    EpisodeSpecFile,
    EditPlan,
    EditSegment,
    RiskLevel,
    EditorialMode,
    AudioMode,
    load_episode_spec,
    sanitize_asr_text,
)
from src.s01_ingest import (
    probe_media,
    extract_audio_tracks,
    extract_subtitles,
    slice_source_media,
    build_proxy_video,
    run_ingest,
)


def _create_synthetic_mkv(path: Path, channels: int = 6, duration: float = 6.0) -> None:
    """Create a real synthetic MKV with 5.1 (or 2.0) audio + embedded SRT subtitle stream."""
    srt_path = path.with_suffix(".tmp.srt")
    srt_path.write_text(
        "1\n00:00:00,500 --> 00:00:02,200\nAw geez, what happened here?\n\n"
        "2\n00:00:03,200 --> 00:00:04,700\nYa, you betcha.\n",
        encoding="utf-8",
    )
    layout = "5.1(side)" if channels == 6 else "stereo"
    # Distinct center frequency vs side music tone to test FC extraction
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"testsrc2=size=640x360:rate=24:duration={duration}",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration}",
        "-f", "srt", "-i", str(srt_path),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ac", str(channels), "-channel_layout", layout,
        "-c:s", "srt",
        str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    srt_path.unlink(missing_ok=True)


def test_load_episode_spec_and_sanitize_asr():
    spec_path = Path(__file__).resolve().parent.parent / "episode_spec.yaml"
    spec = load_episode_spec(spec_path)
    assert isinstance(spec, EpisodeSpecFile)
    assert spec.episode.id == "fargo_s01e01"
    assert spec.fingerprint_defense.output_fps == 30
    assert spec.fingerprint_defense.horizontal_mirror is False
    assert spec.global_targets.original_acting_ratio == (0.50, 0.70)

    cleaned, replacements = sanitize_asr_text(
        "他抄起锤子杀妻后还搞了个自残，最后被塞进碎尸机里，场面十分血腥。",
        spec.compliance_policy.asr_banned_lexicon,
    )
    assert "杀妻" not in cleaned
    assert "自残" not in cleaned
    assert "碎尸" not in cleaned
    assert "血腥" not in cleaned
    assert "送老婆永久闭麦" in cleaned
    assert len(replacements) >= 4


def test_edit_plan_segment_validation():
    seg = EditSegment(
        seg_id="seg_0001",
        mode=EditorialMode.PLAY_VERBATIM,
        src_in=0.0,
        src_out=7.5,
        duration=7.5,
        speed=1.0,
        risk_level=RiskLevel.SAFE,
        audio_mode=AudioMode.FC_DIALOGUE_PITCHED,
    )
    plan = EditPlan(episode_id="fargo_s01e01", target_duration_sec=2400.0, segments=[seg])
    assert plan.segments[0].seg_id == "seg_0001"
    with pytest.raises(ValueError):
        # Empty segment id or negative duration should fail validation
        EditSegment(
            seg_id="",
            mode=EditorialMode.PLAY_VERBATIM,
            src_in=5.0,
            src_out=2.0,
            duration=-1.0,
        )


def test_probe_and_ingest_51_surround(tmp_path: Path):
    mkv = tmp_path / "sample_51.mkv"
    _create_synthetic_mkv(mkv, channels=6, duration=5.0)

    probe = probe_media(mkv)
    assert probe.audio_channels == 6
    assert "5.1" in probe.channel_layout
    assert probe.subtitle_codec in ("subrip", "srt")
    assert probe.duration_sec == pytest.approx(5.0, abs=0.4)

    work_dir = tmp_path / "work"
    manifest = run_ingest(mkv, work_dir=work_dir, slice_end="00:00:04")
    assert manifest.audio_strategy == "5.1_fc_center"
    assert Path(manifest.dialogue_wav_path).exists()
    assert Path(manifest.subtitles_srt_path).exists()
    assert Path(manifest.proxy_mp4_path).exists()
    assert Path(manifest.working_video_path).exists()

    # Sliced proxy video should be ~4s (overlapping SRT cue ending at 4.7s can extend MKV container tag)
    proxy_probe = probe_media(Path(manifest.proxy_mp4_path))
    assert proxy_probe.duration_sec <= 4.3
    assert "Aw geez" in Path(manifest.subtitles_srt_path).read_text(encoding="utf-8")


def test_ingest_stereo_fallback_creates_local_audio(tmp_path: Path):
    mkv = tmp_path / "sample_20.mkv"
    _create_synthetic_mkv(mkv, channels=2, duration=4.0)

    probe = probe_media(mkv)
    assert probe.audio_channels == 2

    work_dir = tmp_path / "work20"
    manifest = run_ingest(mkv, work_dir=work_dir)
    assert manifest.audio_strategy == "stereo_local_fallback"
    assert Path(manifest.dialogue_wav_path).exists()
    assert manifest.stereo_flac_for_colab_path is not None
    assert Path(manifest.stereo_flac_for_colab_path).exists()
