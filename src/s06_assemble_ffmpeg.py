from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import json
from pathlib import Path
import subprocess
from typing import Optional
import wave

from src.models import (
    AudioMode,
    EditPlan,
    EditSegment,
    EditorialMode,
    EpisodeSpecFile,
    RiskLevel,
)


def _segment_hash(seg: EditSegment, spec: EpisodeSpecFile, source_video: Path, dialogue_wav: Path) -> str:
    payload = {
        "sync_arch": "split_master_v2",
        "seg": seg.model_dump(),
        "fp": spec.fingerprint_defense.model_dump(),
        "comp": spec.compliance_policy.model_dump(),
        "src_mtime": source_video.stat().st_mtime if source_video.exists() else 0,
        "dlg_mtime": dialogue_wav.stat().st_mtime if dialogue_wav.exists() else 0,
        "tts_mtime": Path(seg.tts_audio_path).stat().st_mtime if seg.tts_audio_path and Path(seg.tts_audio_path).exists() else 0,
        "ins_mtime": Path(seg.visual_insert_path).stat().st_mtime if seg.visual_insert_path and Path(seg.visual_insert_path).exists() else 0,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _compliance_video_filters(seg: EditSegment, spec: EpisodeSpecFile) -> list[str]:
    filters: list[str] = []
    risks = [seg.risk_level] + ([seg.secondary_risk] if seg.secondary_risk else [])
    for r in risks:
        if r == RiskLevel.BLOOD_DESAT:
            sat_shift = max(-1.0, min(0.0, spec.compliance_policy.blood_red_desat_pct / 100.0))
            filters.append(f"huesaturation=colors=r+m:saturation={sat_shift:.2f}")
        elif r == RiskLevel.CORPSE_COOL:
            sat = max(0.2, 1.0 + spec.compliance_policy.corpse_desat_pct / 100.0)
            filters.append(f"eq=saturation={sat:.2f}")
        elif r == RiskLevel.NUDITY_BLUR:
            filters.append("boxblur=14:2")
        elif r == RiskLevel.SELF_HARM_SKIP:
            filters.append("eq=saturation=0.0:brightness=-0.15")
        elif r == RiskLevel.IMPACT_CUTOFF_2F:
            filters.append("eq=contrast=1.08:saturation=0.75")
    return filters


def render_segment(
    seg: EditSegment,
    spec: EpisodeSpecFile,
    source_video: Path,
    dialogue_wav: Path,
    seg_out_mp4: Path,
    force: bool = False,
) -> bool:
    """Render a frame-exact video-only MP4 + sample-exact 48kHz PCM WAV pair for zero-drift concatenation."""
    seg_out_mp4.parent.mkdir(parents=True, exist_ok=True)
    seg_out_wav = seg_out_mp4.with_suffix(".wav")
    hash_path = seg_out_mp4.with_suffix(".sha256")
    cur_hash = _segment_hash(seg, spec, source_video, dialogue_wav)
    if (
        not force
        and seg_out_mp4.exists()
        and seg_out_wav.exists()
        and hash_path.exists()
        and hash_path.read_text().strip() == cur_hash
    ):
        return False

    W = spec.fingerprint_defense.output_width
    H = spec.fingerprint_defense.output_height
    FPS = spec.fingerprint_defense.output_fps
    SAMPLE_RATE = 48000
    n_frames = max(1, int(round(seg.duration * FPS)))
    dur = n_frames / float(FPS)
    exact_samples = int(round(dur * SAMPLE_RATE))

    # Snap source seek to exact frame boundary so video & PCM dialogue start on the same sample
    src_in = max(0.0, round(seg.src_in * FPS) / float(FPS))
    src_out = max(src_in, round(seg.src_out * FPS) / float(FPS))

    cmd: list[str] = ["ffmpeg", "-y"]
    if seg.mode == EditorialMode.PAUSE_TEARDOWN and seg.visual_insert_path and Path(seg.visual_insert_path).exists():
        cmd.extend(["-loop", "1", "-t", f"{dur + 0.5:.3f}", "-i", str(seg.visual_insert_path)])
    elif seg.mode == EditorialMode.PAUSE_TEARDOWN:
        cmd.extend(["-ss", f"{max(0.0, src_in - 0.04):.3f}", "-i", str(source_video)])
    else:
        src_span = max(0.2, src_out - src_in)
        cmd.extend(["-ss", f"{src_in:.6f}", "-t", f"{src_span + 0.25:.6f}", "-i", str(source_video)])

    input_idx = 1
    show_audio_idx: Optional[int] = None
    if seg.mode in (EditorialMode.PLAY_VERBATIM, EditorialMode.VO_OVER_FOOTAGE) and seg.audio_mode != AudioMode.VO_ONLY_AMBIENT_BED:
        src_span = max(0.2, src_out - src_in)
        cmd.extend(["-ss", f"{src_in:.6f}", "-t", f"{src_span + 0.25:.6f}", "-i", str(dialogue_wav)])
        show_audio_idx = input_idx
        input_idx += 1

    tts_audio_idx: Optional[int] = None
    if seg.tts_audio_path and Path(seg.tts_audio_path).exists():
        cmd.extend(["-i", str(seg.tts_audio_path)])
        tts_audio_idx = input_idx
        input_idx += 1

    overlay_inputs: list[tuple[int, object]] = []
    for ov in seg.overlays:
        if ov.png_path and Path(ov.png_path).exists():
            cmd.extend(["-loop", "1", "-t", f"{dur + 0.5:.3f}", "-i", str(ov.png_path)])
            overlay_inputs.append((input_idx, ov))
            input_idx += 1

    # Build Video Filtergraph with frame-exact count guarantee
    v_steps: list[str] = [f"scale={W}:{H}:force_original_aspect_ratio=increase", f"crop={W}:{H}"]
    if seg.mode == EditorialMode.PAUSE_TEARDOWN and not (seg.visual_insert_path and Path(seg.visual_insert_path).exists()):
        v_steps.append(f"tpad=stop_mode=clone:stop_duration={dur + 0.5:.3f}")
        v_steps.append("eq=brightness=-0.18")
    else:
        if seg.crop_pct > 100 and seg.mode != EditorialMode.PAUSE_TEARDOWN:
            sw = (int(W * seg.crop_pct / 100.0) // 2) * 2
            sh = (int(H * seg.crop_pct / 100.0) // 2) * 2
            anchor_y = max(0.0, min(1.0, spec.fingerprint_defense.crop_anchor_y))
            x_off = max(0, (sw - W) // 2)
            y_off = max(0, min(sh - H, int(round((sh - H) * anchor_y))))
            v_steps.extend([f"scale={sw}:{sh}", f"crop={W}:{H}:{x_off}:{y_off}"])
        if abs(seg.speed - 1.0) > 0.01:
            v_steps.append(f"setpts=PTS/{seg.speed:.4f}")
        pad_tail = max(0.3, seg.freeze_tail_sec + 0.3)
        v_steps.append(f"tpad=stop_mode=clone:stop_duration={pad_tail:.3f}")
        if seg.mode != EditorialMode.PAUSE_TEARDOWN:
            v_steps.append("eq=contrast=1.03:brightness=-0.01")

    v_steps.extend(_compliance_video_filters(seg, spec))
    v_steps.extend([f"fps={FPS}", f"trim=end_frame={n_frames}", "setpts=PTS-STARTPTS", "format=yuv420p"])

    filter_parts: list[str] = [f"[0:v]{','.join(v_steps)}[vbase]"]
    cur_v = "vbase"
    for k, (ov_idx, ov) in enumerate(overlay_inputs):
        nxt_v = f"vov{k}"
        s_t = max(0.0, round(ov.start_sec, 3))
        e_t = max(s_t + 0.1, min(dur, round(ov.end_sec, 3)))
        filter_parts.append(
            f"[{cur_v}][{ov_idx}:v]overlay=x={ov.x}:y={ov.y}:shortest=1:enable='between(t,{s_t:.3f},{e_t:.3f})'[{nxt_v}]"
        )
        cur_v = nxt_v

    # Build Audio Filtergraph (always include subtle -28dB ambient drone to break audio fingerprinting)
    bed_db = spec.fingerprint_defense.ambient_bed_db
    filter_parts.append(
        f"anoisesrc=color=pink:sample_rate={SAMPLE_RATE}:duration={dur + 0.2:.3f},"
        f"lowpass=f=300,volume={bed_db:.1f}dB,aformat=sample_rates={SAMPLE_RATE}:channel_layouts=stereo,"
        f"atrim=end_sample={exact_samples},asetpts=PTS-STARTPTS[abed]"
    )

    audio_sources: list[str] = []
    if show_audio_idx is not None:
        pitch_factor = 2.0 ** (spec.fingerprint_defense.pitch_shift_semitones / 12.0)
        tempo_comp = 1.0 / pitch_factor
        # Resample to 48kHz FIRST so asetrate pitch math is exact regardless of source sample rate
        a_steps = [
            f"aresample={SAMPLE_RATE}",
            f"asetrate={SAMPLE_RATE}*{pitch_factor:.6f}",
            f"aresample={SAMPLE_RATE}",
            f"atempo={tempo_comp:.6f}",
        ]
        if abs(seg.speed - 1.0) > 0.01:
            a_steps.append(f"atempo={seg.speed:.4f}")
        if seg.audio_mode == AudioMode.FC_DIALOGUE_DUCKED:
            a_steps.append(f"lowpass=f=450,volume={spec.compliance_policy.sfx_gore_duck_db:.1f}dB")
        else:
            a_steps.append("volume=-2dB")
        a_steps.extend(["apad", f"atrim=end_sample={exact_samples}", "asetpts=PTS-STARTPTS", f"aformat=sample_rates={SAMPLE_RATE}:channel_layouts=stereo"])
        filter_parts.append(f"[{show_audio_idx}:a]{','.join(a_steps)}[ashow]")
        audio_sources.append("[ashow]")

    if tts_audio_idx is not None:
        t_steps = [
            "volume=1.08",
            "apad",
            f"atrim=end_sample={exact_samples}",
            "asetpts=PTS-STARTPTS",
            f"aformat=sample_rates={SAMPLE_RATE}:channel_layouts=stereo",
        ]
        filter_parts.append(f"[{tts_audio_idx}:a]{','.join(t_steps)}[atts]")
        audio_sources.append("[atts]")

    if "[ashow]" in audio_sources and "[atts]" in audio_sources:
        filter_parts.append("[atts]asplit=2[sc][vox]")
        filter_parts.append("[ashow][sc]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=400[aduck]")
        filter_parts.append(
            f"[aduck][vox][abed]amix=inputs=3:normalize=0:duration=first,"
            f"apad,atrim=end_sample={exact_samples},asetpts=PTS-STARTPTS,"
            f"aformat=sample_rates={SAMPLE_RATE}:channel_layouts=stereo[aout]"
        )
    elif audio_sources:
        src_lbl = audio_sources[0]
        filter_parts.append(
            f"{src_lbl}[abed]amix=inputs=2:normalize=0:duration=first,"
            f"apad,atrim=end_sample={exact_samples},asetpts=PTS-STARTPTS,"
            f"aformat=sample_rates={SAMPLE_RATE}:channel_layouts=stereo[aout]"
        )
    else:
        filter_parts.append("[abed]acopy[aout]")

    filter_complex = ";".join(filter_parts)

    # Single-pass dual output: video-only MP4 (exact frame count) + lossless PCM WAV (exact sample count)
    out_tail_v_vt = [
        "-map", f"[{cur_v}]",
        "-frames:v", str(n_frames),
        "-r", str(FPS),
        "-video_track_timescale", "90000",
        "-c:v", "h264_videotoolbox", "-b:v", "6M",
        "-an",
        str(seg_out_mp4),
    ]
    out_tail_v_sw = [
        "-map", f"[{cur_v}]",
        "-frames:v", str(n_frames),
        "-r", str(FPS),
        "-video_track_timescale", "90000",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-an",
        str(seg_out_mp4),
    ]
    out_tail_a = [
        "-map", "[aout]",
        "-vn",
        "-c:a", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-ac", "2",
        str(seg_out_wav),
    ]

    cmd_vt = cmd + ["-filter_complex", filter_complex] + out_tail_v_vt + out_tail_a
    res = subprocess.run(cmd_vt, capture_output=True, text=True)
    if res.returncode != 0:
        cmd_sw = cmd + ["-filter_complex", filter_complex] + out_tail_v_sw + out_tail_a
        subprocess.run(cmd_sw, check=True, capture_output=True, text=True)

    hash_path.write_text(cur_hash, encoding="utf-8")
    return True


def concat_segments(segment_paths: list[Path], output_mp4: Path) -> Path:
    """Legacy stream-copy concat helper retained for backwards compatibility."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    list_file = output_mp4.parent / f".concat_{output_mp4.stem}.txt"
    lines = [f"file '{p.resolve().as_posix()}'" for p in segment_paths]
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        cmd = [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0",
            "-i", str(list_file),
            "-c", "copy",
            "-movflags", "+faststart",
            str(output_mp4),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    finally:
        list_file.unlink(missing_ok=True)
    return output_mp4


def concat_split_master(video_paths: list[Path], wav_paths: list[Path], output_mp4: Path) -> Path:
    """Losslessly join video-only MP4s and sample-exact PCM WAVs, then encode AAC ONCE for 0.000s A/V drift."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    list_file = output_mp4.parent / f".concat_v_{output_mp4.stem}.txt"
    tmp_video = output_mp4.parent / f".master_v_{output_mp4.stem}.mp4"
    tmp_audio = output_mp4.parent / f".master_a_{output_mp4.stem}.wav"
    list_file.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in video_paths) + "\n", encoding="utf-8")
    try:
        # 1. Stream-copy join video-only MP4 segments (zero re-encode)
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c:v", "copy", "-an", str(tmp_video)],
            check=True, capture_output=True, text=True,
        )
        # 2. Byte-exact PCM WAV concat (zero AAC priming drift!)
        with wave.open(str(tmp_audio), "wb") as out_wf:
            params_set = False
            for wp in wav_paths:
                with wave.open(str(wp), "rb") as in_wf:
                    if not params_set:
                        out_wf.setparams(in_wf.getparams())
                        params_set = True
                    out_wf.writeframes(in_wf.readframes(in_wf.getnframes()))
        # 3. Single final mux + single AAC encode with exact 0.000s start times
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(tmp_video),
                "-i", str(tmp_audio),
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                "-movflags", "+faststart",
                str(output_mp4),
            ],
            check=True, capture_output=True, text=True,
        )
    finally:
        list_file.unlink(missing_ok=True)
        tmp_video.unlink(missing_ok=True)
        tmp_audio.unlink(missing_ok=True)
    return output_mp4


def assemble_episode(
    spec: EpisodeSpecFile,
    plan: EditPlan,
    source_video: Path | str,
    dialogue_wav: Path | str,
    work_dir: Path | str,
    output_mp4: Path | str,
    force_seg_id: Optional[str] = None,
    max_workers: int = 2,
) -> dict[str, object]:
    """Render all cached/dirty segments with 2-worker parallelism and split-master mux into final MP4."""
    src = Path(source_video)
    dlg = Path(dialogue_wav)
    segs_dir = Path(work_dir) / "segs"
    segs_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[EditSegment, Path, bool]] = []
    for seg in plan.segments:
        out_seg = segs_dir / f"{seg.seg_id}.mp4"
        force = force_seg_id == seg.seg_id
        tasks.append((seg, out_seg, force))

    rendered_count = 0
    cached_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(render_segment, seg, spec, src, dlg, out_p, force)
            for seg, out_p, force in tasks
        ]
        for fut in futures:
            if fut.result():
                rendered_count += 1
            else:
                cached_count += 1

    video_paths = [out_p for _, out_p, _ in tasks]
    wav_paths = [out_p.with_suffix(".wav") for _, out_p, _ in tasks]
    final_path = concat_split_master(video_paths, wav_paths, Path(output_mp4))
    return {
        "rendered": rendered_count,
        "cached": cached_count,
        "total_segments": len(tasks),
        "output_mp4": str(final_path),
    }


def generate_review_html(
    spec: EpisodeSpecFile,
    plan: EditPlan,
    final_mp4: Path | str,
    out_html: Path | str,
) -> Path:
    """Generate a self-contained browser review studio HTML listing every segment & instant re-render command."""
    out_path = Path(out_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mp4_rel = Path(final_mp4).resolve().as_uri()

    rows_html: list[str] = []
    timeline_pos = 0.0
    for seg in plan.segments:
        mm, ss = divmod(int(timeline_pos), 60)
        cmd_str = f"uv run python run_episode.py --spec episode_spec.yaml --rerender-seg {seg.seg_id}"
        risk_cls = "risk-warn" if seg.risk_level != RiskLevel.SAFE else "risk-safe"
        rows_html.append(
            f"""
            <tr>
              <td><button class="jump" onclick="jumpTo({timeline_pos:.2f})">{mm:02d}:{ss:02d}</button><br><code>{html.escape(seg.seg_id)}</code></td>
              <td><span class="badge mode-{seg.mode.value}">{seg.mode.value}</span><br><small>{seg.duration:.1f}s ({seg.speed:.2f}x)</small></td>
              <td><span class="badge {risk_cls}">{seg.risk_level.value}</span><br><small>{seg.audio_mode.value}</small></td>
              <td>{html.escape(seg.narration_text or '— (原片原声保留)')}<br><small class="muted">{html.escape(seg.notes)}</small></td>
              <td><code class="cmd">{html.escape(cmd_str)}</code></td>
            </tr>
            """
        )
        timeline_pos += seg.duration

    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<title>{html.escape(spec.episode.publish_title_zh)} · AI 审片台</title>
<style>
  body {{ font-family: "PingFang SC", sans-serif; background: #0d1117; color: #e6edf3; margin: 0; padding: 24px; }}
  .top {{ display: grid; grid-template-columns: 1.2fr 1fr; gap: 24px; margin-bottom: 24px; align-items: start; }}
  video {{ width: 100%; border-radius: 12px; border: 1px solid #30363d; background: #000; }}
  .meta {{ background: #161b22; padding: 18px; border-radius: 12px; border: 1px solid #30363d; }}
  .stat {{ display: inline-block; margin-right: 12px; padding: 6px 12px; background: #21262d; border-radius: 8px; font-weight: 700; color: #f5c451; }}
  table {{ width: 100%; border-collapse: collapse; background: #161b22; border-radius: 12px; overflow: hidden; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #21262d; text-align: left; vertical-align: top; font-size: 14px; }}
  th {{ background: #1f242d; color: #8b949e; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
  .mode-PLAY_VERBATIM {{ background: #1f6feb33; color: #58a6ff; }}
  .mode-VO_OVER_FOOTAGE {{ background: #8957e533; color: #d2a8ff; }}
  .mode-PAUSE_TEARDOWN {{ background: #f5c45133; color: #f5c451; }}
  .risk-safe {{ background: #23863633; color: #3fb950; }}
  .risk-warn {{ background: #da363333; color: #ff7b72; }}
  .jump {{ background: #f5c451; color: #111; border: none; border-radius: 6px; padding: 3px 8px; cursor: pointer; font-weight: 700; }}
  .cmd {{ font-size: 12px; color: #79c0ff; user-select: all; }}
  .muted {{ color: #8b949e; }}
</style>
</head>
<body>
  <div class="top">
    <video id="player" controls src="{mp4_rel}"></video>
    <div class="meta">
      <h2>{html.escape(spec.episode.publish_title_zh)}</h2>
      <p class="muted">人设：{html.escape(spec.series.persona)}</p>
      <div>
        <span class="stat">总时长 {plan.actual_duration_sec:.1f}s</span>
        <span class="stat">原片演技占比 {plan.original_ratio * 100:.1f}%</span>
        <span class="stat">总段数 {len(plan.segments)}</span>
      </div>
      <p class="muted" style="margin-top:14px">点击任意时间点可跳转试看；如需调整某段，直接修改 <code>edit_plan.json</code> 并运行右侧重渲命令（秒级更新）。</p>
    </div>
  </div>
  <table>
    <thead><tr><th>时间 / ID</th><th>模式</th><th>合规 / 音轨</th><th>内容与旁白</th><th>局部重渲命令</th></tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
  <script>
    function jumpTo(t) {{
      const v = document.getElementById('player');
      v.currentTime = t;
      v.play();
    }}
  </script>
</body>
</html>
"""
    out_path.write_text(page, encoding="utf-8")
    return out_path
