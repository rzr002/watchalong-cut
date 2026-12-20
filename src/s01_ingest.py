from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from typing import Optional

from src.models import IngestManifest, ProbeResult

TEXT_SUBTITLE_CODECS = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"}


def _parse_fps(rate_str: str) -> float:
    if not rate_str or "/" not in rate_str:
        return float(rate_str or 24.0)
    num, den = rate_str.split("/", 1)
    den_f = float(den) if float(den) != 0 else 1.0
    return round(float(num) / den_f, 3)


def probe_media(video_path: Path | str) -> ProbeResult:
    """Inspect video, audio layout, and subtitle streams via ffprobe."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Input video not found: {path}")

    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_format",
        "-show_streams",
        "-of", "json",
        str(path),
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    data = json.loads(proc.stdout)

    streams = data.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    s_stream = next((s for s in streams if s.get("codec_type") == "subtitle"), None)

    if v_stream is None:
        raise ValueError(f"No video stream found in {path}")

    duration = float(data.get("format", {}).get("duration") or v_stream.get("duration") or 0.0)
    return ProbeResult(
        path=str(path),
        duration_sec=duration,
        width=int(v_stream.get("width", 1920)),
        height=int(v_stream.get("height", 1080)),
        fps=_parse_fps(v_stream.get("r_frame_rate", "24/1")),
        audio_channels=int(a_stream.get("channels", 2)) if a_stream else 0,
        channel_layout=str(a_stream.get("channel_layout", "stereo")) if a_stream else "none",
        subtitle_codec=str(s_stream.get("codec_name")) if s_stream else None,
    )


def slice_source_media(source_path: Path, out_path: Path, slice_end: str) -> Path:
    """Slice source media from 00:00:00 to slice_end for fast vertical-slice runs."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Re-encode video quickly with libx264/videotoolbox only if needed? Stream copy preserves
    # exact 5.1 layout and subtitle tracks instantaneously on MKV containers.
    cmd = [
        "ffmpeg", "-y",
        "-i", str(source_path),
        "-t", slice_end,
        "-map", "0:v:0",
        "-map", "0:a:0?",
        "-map", "0:s:0?",
        "-c", "copy",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out_path


def extract_audio_tracks(
    video_path: Path,
    out_dir: Path,
    probe: ProbeResult,
) -> tuple[str, Path, Optional[Path], Optional[Path]]:
    """Extract clean dialogue track. Uses 5.1 FC center channel when available; stereo fallback otherwise."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dialogue_wav = out_dir / "dialogue_fc.wav"
    sfx_wav: Optional[Path] = None
    colab_flac: Optional[Path] = None

    has_center = probe.audio_channels >= 6 or "5.1" in probe.channel_layout or "7.1" in probe.channel_layout
    if has_center:
        strategy = "5.1_fc_center"
        cmd_fc = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-map", "0:a:0",
            "-af", "pan=mono|c0=FC,highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11",
            "-ar", "48000",
            "-c:a", "pcm_s16le",
            str(dialogue_wav),
        ]
        subprocess.run(cmd_fc, check=True, capture_output=True)
        # Extract surround L/R bed lightly as optional SFX reference
        sfx_wav = out_dir / "surround_sfx.wav"
        cmd_sfx = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-map", "0:a:0",
            "-af", "pan=stereo|c0=0.5*FL+0.5*SL|c1=0.5*FR+0.5*SR",
            "-ar", "48000",
            "-c:a", "pcm_s16le",
            str(sfx_wav),
        ]
        subprocess.run(cmd_sfx, check=True, capture_output=True)
    else:
        strategy = "stereo_local_fallback"
        # Export compressed 48kHz stereo FLAC for optional Colab BandIt v2 3-stem upload
        colab_flac = out_dir / "stereo_for_colab_bandit.flac"
        cmd_flac = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-map", "0:a:0",
            "-ar", "48000", "-ac", "2",
            "-c:a", "flac",
            str(colab_flac),
        ]
        subprocess.run(cmd_flac, check=True, capture_output=True)
        # Local non-blocking speech-band isolated dialogue fallback for immediate offline runs
        cmd_local = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-map", "0:a:0",
            "-af", "pan=mono|c0=0.5*FL+0.5*FR,highpass=f=200,lowpass=f=3600,loudnorm=I=-16:TP=-1.5:LRA=11",
            "-ar", "48000",
            "-c:a", "pcm_s16le",
            str(dialogue_wav),
        ]
        subprocess.run(cmd_local, check=True, capture_output=True)

    return strategy, dialogue_wav, sfx_wav, colab_flac


def extract_subtitles(
    video_path: Path,
    out_dir: Path,
    probe: ProbeResult,
    explicit_srt: Optional[Path] = None,
    dialogue_wav: Optional[Path] = None,
) -> Path:
    """Extract text subtitles to .srt, with optional mlx-whisper fallback for PGS/missing subs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_srt = out_dir / "subtitles.srt"

    if explicit_srt and explicit_srt.exists():
        shutil.copy2(explicit_srt, out_srt)
        return out_srt

    if probe.subtitle_codec and probe.subtitle_codec.lower() in TEXT_SUBTITLE_CODECS:
        cmd = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-map", "0:s:0",
            str(out_srt),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        if out_srt.exists() and out_srt.stat().st_size > 0:
            return out_srt

    # Fallback: try mlx_whisper if installed and audio exists
    if dialogue_wav and dialogue_wav.exists() and shutil.which("mlx_whisper"):
        cmd_w = [
            "mlx_whisper",
            str(dialogue_wav),
            "--output-dir", str(out_dir),
            "--output-format", "srt",
        ]
        subprocess.run(cmd_w, check=True, capture_output=True)
        generated = out_dir / f"{dialogue_wav.stem}.srt"
        if generated.exists():
            shutil.move(str(generated), str(out_srt))
            return out_srt

    # Graceful empty cue file so downstream steps handle silent/unsubtitled media cleanly
    out_srt.write_text("", encoding="utf-8")
    return out_srt


def build_proxy_video(video_path: Path, out_dir: Path) -> Path:
    """Create a fast 480p proxy using Apple M4 VideoToolbox (falling back to libx264 if needed)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    proxy_path = out_dir / "proxy_480p.mp4"
    cmd_vt = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vf", "scale=854:480:force_original_aspect_ratio=decrease,pad=854:480:(ow-iw)/2:(oh-ih)/2",
        "-r", "24",
        "-c:v", "h264_videotoolbox", "-b:v", "1200k",
        "-an",
        str(proxy_path),
    ]
    res = subprocess.run(cmd_vt, capture_output=True)
    if res.returncode != 0:
        cmd_sw = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-vf", "scale=854:480:force_original_aspect_ratio=decrease,pad=854:480:(ow-iw)/2:(oh-ih)/2",
            "-r", "24",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26",
            "-an",
            str(proxy_path),
        ]
        subprocess.run(cmd_sw, check=True, capture_output=True)
    return proxy_path


def run_ingest(
    source_video: Path | str,
    work_dir: Path | str,
    explicit_subtitle: Optional[Path | str] = None,
    slice_end: Optional[str] = None,
) -> IngestManifest:
    """Execute Stage 1 media probing, slicing, center-channel extraction, subs, and 480p proxy."""
    src_path = Path(source_video)
    w_dir = Path(work_dir)
    ingest_dir = w_dir / "ingest"
    ingest_dir.mkdir(parents=True, exist_ok=True)

    working_video = src_path
    if slice_end:
        sliced_path = ingest_dir / f"source_slice{src_path.suffix or '.mkv'}"
        working_video = slice_source_media(src_path, sliced_path, slice_end)

    probe = probe_media(working_video)
    strategy, dialogue_wav, sfx_wav, colab_flac = extract_audio_tracks(working_video, ingest_dir, probe)
    sub_path = extract_subtitles(
        working_video,
        ingest_dir,
        probe,
        explicit_srt=Path(explicit_subtitle) if explicit_subtitle else None,
        dialogue_wav=dialogue_wav,
    )
    proxy_mp4 = build_proxy_video(working_video, ingest_dir)

    manifest = IngestManifest(
        source_video_path=str(src_path),
        working_video_path=str(working_video),
        proxy_mp4_path=str(proxy_mp4),
        audio_strategy=strategy,
        dialogue_wav_path=str(dialogue_wav),
        sfx_wav_path=str(sfx_wav) if sfx_wav else None,
        stereo_flac_for_colab_path=str(colab_flac) if colab_flac else None,
        subtitles_srt_path=str(sub_path),
        probe=probe,
    )
    (ingest_dir / "ingest_manifest.json").write_text(
        manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return manifest
