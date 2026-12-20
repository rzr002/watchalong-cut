from pathlib import Path

import httpx
from PIL import Image

from src.models import (
    EditPlan,
    EditSegment,
    EditorialMode,
    OverlayAssetSpec,
    ScorecardSpec,
    ShotInfo,
    VerifiedEvent,
    load_episode_spec,
)
from src.s05_render_assets import (
    _wrap_subtitle_lines,
    fetch_wikimedia_cc_image,
    render_subtitle_strip_png,
    render_xray_card_png,
    render_zoom_callout_png,
    run_render_assets,
)


def test_render_xray_card_transparent_png(tmp_path: Path):
    out = tmp_path / "card.png"
    res = render_xray_card_png(
        badge="现实考据",
        title="1986 碎木机真案原型",
        body="剧情纯属虚构，但碎木机桥段来自理查德·克罗夫茨杀妻真案。",
        source="Wikipedia · Richard Crafts",
        scorecard=ScorecardSpec(label_a="案件真伪 1/5", label_b="离谱写实 5/5"),
        out_png=out,
    )
    assert res.exists()
    im = Image.open(res)
    assert im.mode == "RGBA"
    assert im.size == (780, 240)
    # Corner must remain transparent
    assert im.getpixel((0, 0))[3] == 0


def test_render_subtitle_strip_transparent_png(tmp_path: Path):
    # Ensure mixed Chinese + English words are never split mid-ASCII-word
    lines = _wrap_subtitle_lines("暂停补个细节：Murder of Helle Crafts。")
    assert all("Murder" in ln or "of" in ln or "Helle" in ln for ln in lines if any(c.isascii() and c.isalpha() for c in ln))
    assert not any(ln.endswith(" o") for ln in lines)

    out = tmp_path / "sub.png"
    res = render_subtitle_strip_png(
        "兄弟们注意看，这里警察查车先摸尾灯是在留指纹！",
        out_png=out,
    )
    assert res.exists()
    im = Image.open(res)
    assert im.mode == "RGBA"
    assert im.size == (1920, 130)
    assert im.getpixel((0, 0))[3] == 0

    out_scrim = tmp_path / "sub_scrim.png"
    render_subtitle_strip_png(
        "这一段旁白盖住原片内嵌字幕避免双重文字打架。",
        out_png=out_scrim,
        height=160,
        cover_burned_in=True,
    )
    im_scrim = Image.open(out_scrim)
    assert im_scrim.size == (1920, 160)
    # Center bottom scrim must be opaque enough to mask burned-in subtitles cleanly
    assert im_scrim.getpixel((960, 145))[3] >= 220


def test_fetch_wikimedia_cc_image_verifies_license_and_200(tmp_path: Path):
    # Create valid small PNG bytes for mock image download
    sample_png = tmp_path / "src.png"
    Image.new("RGB", (400, 300), (60, 80, 100)).save(sample_png)
    png_bytes = sample_png.read_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "commons.wikimedia.org/w/api.php" in url:
            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": {
                            "101": {
                                "title": "File:NonFree.jpg",
                                "imageinfo": [
                                    {
                                        "url": "https://upload.wikimedia.org/nonfree.png",
                                        "extmetadata": {"LicenseShortName": {"value": "Fair use"}},
                                    }
                                ],
                            },
                            "102": {
                                "title": "File:Random_Richard_Crafts_Fake.png",
                                "imageinfo": [
                                    {
                                        "url": "https://upload.wikimedia.org/unrelated.png",
                                        "extmetadata": {"LicenseShortName": {"value": "CC0"}},
                                    }
                                ],
                            },
                            "103": {
                                "title": "File:Bemidji_Winter_Scene.png",
                                "imageinfo": [
                                    {
                                        "url": "https://upload.wikimedia.org/cc_ok.png",
                                        "extmetadata": {"LicenseShortName": {"value": "CC BY-SA 4.0"}},
                                    }
                                ],
                            },
                        }
                    }
                },
            )
        if url in ("https://upload.wikimedia.org/cc_ok.png", "https://upload.wikimedia.org/unrelated.png"):
            return httpx.Response(200, content=png_bytes)
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    res = fetch_wikimedia_cc_image("Bemidji winter", out_dir=tmp_path, http_client=client)
    assert res is not None
    img_path, credit = res
    assert img_path.exists()
    assert "CC BY-SA 4.0" in credit


def test_render_zoom_callout_and_run_render_assets(tmp_path: Path):
    frame = tmp_path / "shot1.jpg"
    Image.new("RGB", (640, 360), (40, 70, 110)).save(frame)
    zoom_out = tmp_path / "zoom.png"
    render_zoom_callout_png(frame, zoom_out, label="红冰铲标记")
    assert zoom_out.exists()
    assert Image.open(zoom_out).size == (1920, 1080)

    spec = load_episode_spec(Path(__file__).resolve().parent.parent / "episode_spec.yaml")
    shots = [ShotInfo(shot_id=1, start_sec=0.0, end_sec=8.0, duration_sec=8.0, keyframe_path=str(frame))]
    events = [
        VerifiedEvent(
            fact_id="curated_01",
            source_url="https://en.wikipedia.org/wiki/Richard_Crafts",
            verified_present=True,
            exact_shot_id=1,
            beat_id="beat_0001",
            timestamp_sec=1.0,
            evidence="Opening shot",
            card_title="真实故事？纯属忽悠",
            card_body="来自1986碎木机真案",
            scorecard=ScorecardSpec(label_a="案件真伪 1/5", label_b="离谱写实 5/5"),
        )
    ]
    plan = EditPlan(
        episode_id=spec.episode.id,
        target_duration_sec=15.0,
        segments=[
            EditSegment(
                seg_id="seg_0001",
                beat_id="beat_0001",
                mode=EditorialMode.PAUSE_TEARDOWN,
                src_in=0.0,
                src_out=0.0,
                duration=5.0,
                narration_text="停一下，这个开头是科恩兄弟忽悠人的。",
                overlays=[
                    OverlayAssetSpec(
                        asset_id="pause_card_curated_01",
                        png_path="",
                        start_sec=0.2,
                        end_sec=4.8,
                        kind="xray_card",
                    )
                ],
            )
        ],
    )
    tts_bounds = {"seg_0001": [{"start_sec": 0.0, "end_sec": 4.2, "text": "停一下，这个开头是科恩兄弟忽悠人的。"}]}
    updated = run_render_assets(
        spec=spec,
        plan=plan,
        verified_events=events,
        shots=shots,
        tts_boundaries=tts_bounds,
        work_dir=tmp_path,
        offline_images=True,
    )
    seg = updated.segments[0]
    assert any(ov.kind == "xray_card" and Path(ov.png_path).exists() for ov in seg.overlays)
    assert any(ov.kind == "subtitle" and Path(ov.png_path).exists() for ov in seg.overlays)
    assert seg.visual_insert_path and Path(seg.visual_insert_path).exists()
