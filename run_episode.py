from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from dotenv import load_dotenv

from src.models import EditPlan, IngestManifest, OverlayAssetSpec, load_episode_spec
from src.s01_ingest import run_ingest
from src.s02_index_grids import run_index_grids
from src.s03_lore_ground import DailyQuotaExhaustedError, run_lore_grounding
from src.s04_plan_and_tts import run_plan_and_tts
from src.s05_render_assets import render_subtitle_strip_png, run_render_assets
from src.s06_assemble_ffmpeg import assemble_episode, generate_review_html
from src.tts_engine import synthesize_speech


def _resolve_path(base_dir: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (base_dir / p)


def _generate_synthetic_demo_mkv(out_mkv: Path, duration: float = 24.0) -> Path:
    """Synthesize a copyright-free 24s 5.1 MKV fixture for 30-second offline pipeline verification."""
    out_mkv.parent.mkdir(parents=True, exist_ok=True)
    srt = out_mkv.with_suffix(".tmp.srt")
    srt.write_text(
        "1\n00:00:00,800 --> 00:00:05,200\nThis is a true story. At the request of the survivors.\n\n"
        "2\n00:00:06,200 --> 00:00:11,200\nLook closely at the detail on the desk in the corner.\n\n"
        "3\n00:00:14,500 --> 00:00:18,000\nIs this what you want? Yes.\n\n"
        "4\n00:00:19,500 --> 00:00:23,200\nNight patrol traffic stop, step out of the vehicle.\n",
        encoding="utf-8",
    )
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "color=c=#1e293b:s=1280x720:r=24:d=6",
        "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=24:d=6",
        "-f", "lavfi", "-i", "color=c=#7f1d1d:s=1280x720:r=24:d=6",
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
        str(out_mkv),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    srt.unlink(missing_ok=True)
    return out_mkv


def main() -> int:
    parser = argparse.ArgumentParser(
        description="watchalong-cut: AI-driven watch-along breakdown & zero-drift Split-Master assembly pipeline."
    )
    parser.add_argument("--spec", default="episode_spec.yaml", help="Path to episode_spec.yaml")
    parser.add_argument("--demo", action="store_true", help="Run zero-API-key synthetic 24s demo end to end")
    parser.add_argument("--slice-end", default=None, help="Optional slice ceiling e.g. 00:08:00 for vertical-slice test")
    parser.add_argument("--work-dir", default=None, help="Override work directory (default: work/<episode.id>)")
    parser.add_argument("--output-mp4", default=None, help="Override output MP4 path (default: outputs/<episode.id>_final.mp4)")
    parser.add_argument("--mock-ai", action="store_true", help="Run offline deterministic planner instead of Gemini API")
    parser.add_argument("--offline", action="store_true", help="Skip external HTTP scraping (Wikipedia/Wikimedia)")
    parser.add_argument("--tts-engine", default=None, help="Override TTS engine (edge | silent_stub)")
    parser.add_argument("--target-duration-sec", type=float, default=None, help="Optional explicit target duration in seconds")
    parser.add_argument("--rerender-seg", default=None, help="Re-render ONLY this segment ID using existing edit_plan.json")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    load_dotenv(project_dir / ".env")

    spec_path = Path(args.spec).resolve()
    spec = load_episode_spec(spec_path)
    spec_base = spec_path.parent

    if args.demo:
        spec.episode.id = "synthetic_demo"
        args.mock_ai = True
        args.offline = True
        args.tts_engine = args.tts_engine or "silent_stub"
        args.slice_end = args.slice_end or "00:00:22"

    ep_id = spec.episode.id
    work_dir = Path(args.work_dir) if args.work_dir else (project_dir / "work" / ep_id)
    output_mp4 = Path(args.output_mp4) if args.output_mp4 else (project_dir / "outputs" / f"{ep_id}_final.mp4")

    # Fast single-segment incremental re-render mode
    if args.rerender_seg:
        manifest_path = work_dir / "ingest" / "ingest_manifest.json"
        plan_path = work_dir / "edit_plan.json"
        if not manifest_path.exists() or not plan_path.exists():
            print(f"ERROR: Missing work artifacts in {work_dir}. Run full pipeline once first.", file=sys.stderr)
            return 2

        manifest = IngestManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        plan = EditPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
        target_seg = next((s for s in plan.segments if s.seg_id == args.rerender_seg), None)
        if target_seg is None:
            print(f"ERROR: Segment '{args.rerender_seg}' not found in {plan_path}.", file=sys.stderr)
            return 2

        if target_seg.narration_text.strip():
            tts_engine = args.tts_engine or spec.tts.engine
            tts_dir = work_dir / "tts"
            audio_p, dur_s, bounds = synthesize_speech(
                target_seg.narration_text,
                out_path=tts_dir / f"{target_seg.seg_id}_rerender",
                engine=tts_engine,
                voice=spec.tts.voice,
                rate=spec.tts.rate,
            )
            target_seg.tts_audio_path = str(audio_p)
            target_seg.tts_duration_sec = dur_s
            target_seg.overlays = [ov for ov in target_seg.overlays if ov.kind != "subtitle"]
            subs_dir = work_dir / "assets" / "subs"
            for idx, b in enumerate(bounds):
                sub_png = subs_dir / f"{target_seg.seg_id}_sub_rerender_{idx:02d}.png"
                render_subtitle_strip_png(b.text, sub_png)
                target_seg.overlays.append(
                    OverlayAssetSpec(
                        asset_id=f"sub_{target_seg.seg_id}_{idx:02d}",
                        png_path=str(sub_png),
                        start_sec=b.start_sec,
                        end_sec=b.end_sec,
                        x=0,
                        y=920,
                        kind="subtitle",
                    )
                )
            plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")

        stats = assemble_episode(
            spec=spec,
            plan=plan,
            source_video=manifest.working_video_path,
            dialogue_wav=manifest.dialogue_wav_path,
            work_dir=work_dir,
            output_mp4=output_mp4,
            force_seg_id=args.rerender_seg,
        )
        review_html = generate_review_html(spec, plan, final_mp4=output_mp4, out_html=work_dir / "review.html")
        stats["review_html"] = str(review_html)
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return 0

    if args.demo:
        src_video = _generate_synthetic_demo_mkv(work_dir / "synthetic_source.mkv")
        explicit_sub = None
    else:
        src_video = _resolve_path(spec_base, spec.episode.input_video)
        if not src_video.exists():
            print(
                f"ERROR: Source video not found at {src_video}.\n"
                "Place your episode file in inputs/, pass --spec, or run with --demo for an offline synthetic test.",
                file=sys.stderr,
            )
            return 2
        explicit_sub = _resolve_path(spec_base, spec.episode.input_subtitle) if spec.episode.input_subtitle else None

    print(f"[s01] Ingesting {src_video} (slice_end={args.slice_end})...")
    manifest = run_ingest(src_video, work_dir=work_dir, explicit_subtitle=explicit_sub, slice_end=args.slice_end)

    print("[s02] Running PySceneDetect + dialogue-bound beat alignment + Pillow contact sheets...")
    shots, beats, _ = run_index_grids(
        manifest.proxy_mp4_path,
        manifest.subtitles_srt_path,
        work_dir=work_dir,
        min_gap_sec=spec.global_targets.min_beat_gap_sec,
    )

    try:
        print("[s03] Scraping lore corpus & running 2-pass visual grounding...")
        verified_events = run_lore_grounding(
            spec=spec,
            shots=shots,
            beats=beats,
            work_dir=work_dir,
            use_mock=args.mock_ai,
            offline_scrape=args.offline,
        )
        print("[s04] Scoring beats, solving duration budget & synthesizing TTS...")
        plan = run_plan_and_tts(
            spec=spec,
            shots=shots,
            beats=beats,
            verified_events=verified_events,
            work_dir=work_dir,
            use_mock=args.mock_ai,
            tts_engine=args.tts_engine,
            target_duration_sec=args.target_duration_sec,
        )
    except DailyQuotaExhaustedError as exc:
        print(f"HALTED (Daily RPD Quota Exhausted): {exc}", file=sys.stderr)
        return 3

    tts_bounds_path = work_dir / "tts_boundaries.json"
    tts_bounds = json.loads(tts_bounds_path.read_text(encoding="utf-8")) if tts_bounds_path.exists() else {}

    print("[s05] Rendering X-Ray cards, subtitle PNGs, and visual inserts...")
    plan = run_render_assets(
        spec=spec,
        plan=plan,
        verified_events=verified_events,
        shots=shots,
        tts_boundaries=tts_bounds,
        work_dir=work_dir,
        offline_images=args.offline,
    )

    print("[s06] Assembling segments via Split-Master zero-drift engine & generating review.html...")
    stats = assemble_episode(
        spec=spec,
        plan=plan,
        source_video=manifest.working_video_path,
        dialogue_wav=manifest.dialogue_wav_path,
        work_dir=work_dir,
        output_mp4=output_mp4,
    )
    review_html = generate_review_html(spec, plan, final_mp4=output_mp4, out_html=work_dir / "review.html")

    summary = {
        **stats,
        "audio_strategy": manifest.audio_strategy,
        "actual_duration_sec": plan.actual_duration_sec,
        "original_ratio": plan.original_ratio,
        "verified_events": len(verified_events),
        "review_html": str(review_html),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
