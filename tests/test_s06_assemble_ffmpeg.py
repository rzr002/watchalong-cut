from pathlib import Path
import subprocess
import time

from PIL import Image
import pytest

from src.models import (
    AudioMode,
    EditPlan,
    EditSegment,
    EditorialMode,
    OverlayAssetSpec,
    RiskLevel,
    load_episode_spec,
)
from src.s01_ingest import probe_media
from src.s05_render_assets import render_subtitle_strip_png, render_xray_card_png
from src.s06_assemble_ffmpeg import (
    assemble_episode,
    generate_review_html,
    render_segment,
)
from src.tts_engine import synthesize_speech


def _create_source_and_audio(tmp_path: Path) -> tuple[Path, Path]:
    src = tmp_path / "src.mkv"
    dlg = tmp_path / "dlg.wav"
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=24:duration=12",
        "-f", "lavfi", "-i", "sine=frequency=330:sample_rate=48000:duration=12",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        str(src),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    cmd_a = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=12",
        "-c:a", "pcm_s16le",
        str(dlg),
    ]
    subprocess.run(cmd_a, check=True, capture_output=True)
    return src, dlg


def test_assemble_all_modes_and_incremental_single_segment_rerender(tmp_path: Path):
    spec = load_episode_spec(Path(__file__).resolve().parent.parent / "episode_spec.yaml")
    src, dlg = _create_source_and_audio(tmp_path)

    card_png = render_xray_card_png(
        badge="现实考据",
        title="1986 碎木机真案",
        body="剧情虚构，细节有现实出处",
        source="Wikipedia",
        scorecard=None,
        out_png=tmp_path / "card.png",
    )
    sub_png = render_subtitle_strip_png("测试一段损友中文字幕条", tmp_path / "sub.png")
    insert_png = tmp_path / "insert.png"
    Image.new("RGB", (1920, 1080), (30, 40, 60)).save(insert_png)

    tts1, dur1, _ = synthesize_speech("第一段倍速过场解说。", tmp_path / "tts1", engine="silent_stub")
    tts2, dur2, _ = synthesize_speech("暂停拆解现实细节。", tmp_path / "tts2", engine="silent_stub")

    plan = EditPlan(
        episode_id="test_ep",
        target_duration_sec=12.0,
        segments=[
            EditSegment(
                seg_id="seg_0001",
                mode=EditorialMode.PLAY_VERBATIM,
                src_in=0.0,
                src_out=4.0,
                duration=4.0,
                speed=1.0,
                risk_level=RiskLevel.BLOOD_DESAT,
                audio_mode=AudioMode.FC_DIALOGUE_PITCHED,
                crop_pct=105,
                overlays=[
                    OverlayAssetSpec(asset_id="c1", png_path=str(card_png), start_sec=0.4, end_sec=3.6, x=48, y=48, kind="xray_card")
                ],
            ),
            EditSegment(
                seg_id="seg_0002",
                mode=EditorialMode.VO_OVER_FOOTAGE,
                src_in=4.0,
                src_out=8.0,
                duration=max(3.0, dur1),
                speed=1.25,
                risk_level=RiskLevel.NUDITY_BLUR,
                audio_mode=AudioMode.VO_ONLY_AMBIENT_BED,
                crop_pct=112,
                narration_text="第一段倍速过场解说。",
                tts_audio_path=str(tts1),
                tts_duration_sec=dur1,
                freeze_tail_sec=max(0.0, dur1 - 3.2),
                overlays=[
                    OverlayAssetSpec(asset_id="s1", png_path=str(sub_png), start_sec=0.0, end_sec=dur1, x=0, y=920, kind="subtitle")
                ],
            ),
            EditSegment(
                seg_id="seg_0003",
                mode=EditorialMode.PAUSE_TEARDOWN,
                src_in=8.0,
                src_out=8.0,
                duration=dur2 + 0.4,
                speed=1.0,
                risk_level=RiskLevel.SAFE,
                audio_mode=AudioMode.VO_ONLY_AMBIENT_BED,
                narration_text="暂停拆解现实细节。",
                tts_audio_path=str(tts2),
                tts_duration_sec=dur2,
                freeze_tail_sec=dur2 + 0.4,
                visual_insert_path=str(insert_png),
                overlays=[
                    OverlayAssetSpec(asset_id="c2", png_path=str(card_png), start_sec=0.2, end_sec=dur2, x=48, y=48, kind="xray_card"),
                    OverlayAssetSpec(asset_id="s2", png_path=str(sub_png), start_sec=0.0, end_sec=dur2, x=0, y=920, kind="subtitle"),
                ],
            ),
        ],
    )

    out_mp4 = tmp_path / "final.mp4"
    stats1 = assemble_episode(spec=spec, plan=plan, source_video=src, dialogue_wav=dlg, work_dir=tmp_path, output_mp4=out_mp4)
    assert out_mp4.exists()
    assert stats1["rendered"] == 3
    assert stats1["cached"] == 0

    probe = probe_media(out_mp4)
    assert probe.width == 1920
    assert probe.height == 1080
    assert probe.fps == pytest.approx(30.0, abs=0.5)
    assert probe.audio_channels == 2
    expected_total = sum(s.duration for s in plan.segments)
    assert probe.duration_sec == pytest.approx(expected_total, abs=0.25)

    # Strict zero-drift A/V sync check across concatenated segments
    import json as _json
    p_streams = _json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,start_time,duration,avg_frame_rate", "-of", "json", str(out_mp4)],
            text=True,
        )
    )["streams"]
    v_s = next(s for s in p_streams if s["codec_type"] == "video")
    a_s = next(s for s in p_streams if s["codec_type"] == "audio")
    assert abs(float(v_s["duration"]) - float(a_s["duration"])) <= 0.04
    assert abs(float(v_s.get("start_time", 0.0)) - float(a_s.get("start_time", 0.0))) <= 0.01
    assert v_s["avg_frame_rate"] == "30/1"

    # Also verify bottom-biased crop anchor stays valid during assembly
    spec.fingerprint_defense.crop_anchor_y = 0.85
    plan.segments[0].crop_pct = 108
    t0 = time.monotonic()
    stats2 = assemble_episode(spec=spec, plan=plan, source_video=src, dialogue_wav=dlg, work_dir=tmp_path, output_mp4=out_mp4)
    elapsed = time.monotonic() - t0
    assert stats2["rendered"] == 3  # fp changed globally (crop_anchor_y)
    assert stats2["cached"] == 0
    assert elapsed < 15.0

    # Now mutate ONLY seg_0001 crop_pct -> seg_0002 & seg_0003 must hit cache!
    plan.segments[0].crop_pct = 104
    t1 = time.monotonic()
    stats3 = assemble_episode(spec=spec, plan=plan, source_video=src, dialogue_wav=dlg, work_dir=tmp_path, output_mp4=out_mp4)
    elapsed2 = time.monotonic() - t1
    assert stats3["rendered"] == 1
    assert stats3["cached"] == 2
    assert elapsed2 < 10.0

    # Generate review.html
    review_path = generate_review_html(spec, plan, final_mp4=out_mp4, out_html=tmp_path / "review.html")
    assert review_path.exists()
    html_text = review_path.read_text(encoding="utf-8")
    assert "seg_0001" in html_text
    assert "blood_desat" in html_text
    assert "--rerender-seg seg_0001" in html_text
