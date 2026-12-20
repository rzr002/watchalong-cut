from __future__ import annotations

import html
import json
from pathlib import Path
import re
from typing import Optional
from urllib.parse import quote

import httpx
from PIL import Image, ImageDraw, ImageEnhance

from src.models import (
    EditPlan,
    EditorialMode,
    EpisodeSpecFile,
    OverlayAssetSpec,
    ScorecardSpec,
    ShotInfo,
    VerifiedEvent,
)
from src.utils import load_cjk_font

DEFAULT_TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "templates" / "xray_card.html"
CC_OK_KEYWORDS = ("cc by", "cc-by", "cc0", "public domain", "pd")


def _find_cached_chrome() -> Optional[Path]:
    candidates = sorted(Path.home().glob(".cache/hyperframes/chrome/chrome-headless-shell/**/chrome-headless-shell"))
    for c in candidates:
        if c.is_file():
            return c
    pw_candidates = sorted(Path.home().glob("Library/Caches/ms-playwright/**/chrome-headless-shell"))
    for c in pw_candidates:
        if c.is_file():
            return c
    return None


def _render_card_pillow_fallback(
    badge: str,
    title: str,
    body: str,
    source: str,
    scorecard: Optional[ScorecardSpec],
    out_png: Path,
) -> Path:
    img = Image.new("RGBA", (780, 240), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rounded_rectangle([(10, 10), (770, 230)], radius=16, fill=(18, 22, 32, 235), outline=(245, 196, 81, 180), width=2)
    draw.rounded_rectangle([(28, 26), (140, 56)], radius=12, fill=(245, 196, 81, 255))
    draw.text((40, 31), badge[:10], fill=(17, 21, 29, 255), font=load_cjk_font(16))
    draw.text((156, 33), source[:45], fill=(154, 167, 189, 255), font=load_cjk_font(14))
    draw.text((28, 70), title[:26], fill=(255, 255, 255, 255), font=load_cjk_font(24))
    draw.text((28, 112), body[:42], fill=(219, 227, 240, 255), font=load_cjk_font(17))
    if len(body) > 42:
        draw.text((28, 140), body[42:84], fill=(219, 227, 240, 255), font=load_cjk_font(17))
    if scorecard:
        draw.rounded_rectangle([(28, 182), (240, 214)], radius=8, fill=(245, 196, 81, 45), outline=(245, 196, 81, 140))
        draw.text((40, 188), scorecard.label_a, fill=(255, 215, 115, 255), font=load_cjk_font(15))
        draw.rounded_rectangle([(256, 182), (468, 214)], radius=8, fill=(245, 196, 81, 45), outline=(245, 196, 81, 140))
        draw.text((268, 188), scorecard.label_b, fill=(255, 215, 115, 255), font=load_cjk_font(15))
    img.save(out_png)
    return out_png


def _build_card_html(
    badge: str,
    title: str,
    body: str,
    source: str,
    scorecard: Optional[ScorecardSpec],
    template_path: Path,
) -> str:
    tpl = template_path.read_text(encoding="utf-8")
    scores_html = ""
    if scorecard:
        scores_html = (
            f'<span class="pill">{html.escape(scorecard.label_a)}</span>'
            f'<span class="pill">{html.escape(scorecard.label_b)}</span>'
        )
    return (
        tpl.replace("{{BADGE}}", html.escape(badge))
        .replace("{{SOURCE}}", html.escape(source))
        .replace("{{TITLE}}", html.escape(title))
        .replace("{{BODY}}", html.escape(body))
        .replace("{{SCORES}}", scores_html)
    )


def render_xray_card_png(
    badge: str,
    title: str,
    body: str,
    source: str,
    scorecard: Optional[ScorecardSpec],
    out_png: Path | str,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
) -> Path:
    """Render an RGBA transparent X-Ray card PNG using cached Chromium via Playwright (or Pillow fallback)."""
    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    chrome_bin = _find_cached_chrome()
    if chrome_bin is not None and template_path.exists():
        try:
            from playwright.sync_api import sync_playwright

            html_str = _build_card_html(badge, title, body, source, scorecard, template_path)
            with sync_playwright() as p:
                browser = p.chromium.launch(executable_path=str(chrome_bin), headless=True)
                page = browser.new_page(viewport={"width": 780, "height": 240})
                page.set_content(html_str)
                page.screenshot(path=str(out_path), omit_background=True)
                browser.close()
            return out_path
        except Exception:
            pass
    return _render_card_pillow_fallback(badge, title, body, source, scorecard, out_path)


def _wrap_subtitle_lines(text: str, max_units: float = 28.0) -> list[str]:
    """Wrap Chinese/English mixed subtitle text cleanly without splitting ASCII words."""
    clean = " ".join(text.strip().split())
    if not clean:
        return [""]
    tokens = re.findall(r"[A-Za-z0-9_.'-]+|.", clean)
    total_units = sum(0.55 if tok.isascii() else 1.0 for tok in tokens)
    if total_units <= max_units:
        return [clean]

    target_first = max(total_units / 2.0, min(max_units, total_units * 0.55))
    lines: list[str] = []
    buf: list[str] = []
    cur_u = 0.0
    for tok in tokens:
        u = 0.55 if tok.isascii() else 1.0
        if buf and (cur_u + u > max_units or (len(lines) == 0 and cur_u >= target_first and tok not in "，。！？；,.!?;")):
            lines.append("".join(buf).strip())
            buf = [tok.lstrip()] if tok.strip() else []
            cur_u = u if buf else 0.0
        else:
            buf.append(tok)
            cur_u += u
    if buf:
        lines.append("".join(buf).strip())
    return [ln for ln in lines if ln] or [clean]


def render_subtitle_strip_png(
    text: str,
    out_png: Path | str,
    width: int = 1920,
    height: int = 130,
    cover_burned_in: bool = False,
) -> Path:
    """Render crisp Chinese commentary subtitle strip onto transparent RGBA PNG (zero ffmpeg drawtext needed)."""
    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")

    if cover_burned_in:
        fade_h = min(28, height // 4)
        for yy in range(fade_h):
            alpha = int(235 * (yy / max(1, fade_h)))
            draw.line([(0, yy), (width, yy)], fill=(9, 12, 18, alpha))
        draw.rectangle([(0, fade_h), (width, height)], fill=(9, 12, 18, 235))

    lines = _wrap_subtitle_lines(text, max_units=28.0)[:2]
    font = load_cjk_font(36 if len(lines) > 1 else 42)

    line_h = 48
    total_h = len(lines) * line_h
    y_start = max(14, (height - total_h) // 2 + (8 if cover_burned_in else 0))
    for i, ln in enumerate(lines):
        bbox = draw.textbbox((0, 0), ln, font=font)
        tw = bbox[2] - bbox[0]
        x = (width - tw) // 2
        y = y_start + i * line_h
        if not cover_burned_in:
            # Subtle dark backdrop pill + thick outline stroke for readability over bright snow frames
            draw.rounded_rectangle([(x - 20, y - 6), (x + tw + 20, y + 40)], radius=10, fill=(10, 14, 20, 145))
        draw.text(
            (x, y),
            ln,
            font=font,
            fill=(255, 255, 255, 255),
            stroke_width=3,
            stroke_fill=(0, 0, 0, 240),
        )
    img.save(out_path)
    return out_path


def fetch_wikimedia_cc_image(
    query: str,
    out_dir: Path | str,
    http_client: Optional[httpx.Client] = None,
) -> Optional[tuple[Path, str]]:
    """Fetch a CC/Public-Domain image via Wikimedia Commons API with strict HTTP 200 & license verification."""
    w_dir = Path(out_dir)
    w_dir.mkdir(parents=True, exist_ok=True)
    close_client = http_client is None
    client = http_client or httpx.Client(timeout=10.0, headers={"User-Agent": "FargoPipeline/0.1 (research)"}, follow_redirects=True)
    try:
        api_url = (
            "https://commons.wikimedia.org/w/api.php"
            f"?action=query&generator=search&gsrnamespace=6&gsrsearch={quote(chr(34) + query + chr(34))}"
            "&gsrlimit=5&prop=imageinfo&iiprop=url|extmetadata&iiurlwidth=1280&format=json"
        )
        resp = client.get(api_url)
        if resp.status_code != 200:
            return None
        norm_phrase = re.sub(r"[\s,_.-]+", " ", query.lower()).strip()
        pages = (resp.json().get("query") or {}).get("pages") or {}
        for page in pages.values():
            norm_title = re.sub(r"[\s,_.-]+", " ", (page.get("title") or "").lower())
            if norm_phrase and norm_phrase not in norm_title:
                continue
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            lic = (info.get("extmetadata", {}).get("LicenseShortName", {}).get("value") or "").strip()
            if not any(kw in lic.lower() for kw in CC_OK_KEYWORDS):
                continue
            img_url = info.get("thumburl") or info.get("url")
            if not img_url:
                continue
            img_resp = client.get(img_url)
            if img_resp.status_code != 200 or not img_resp.content:
                continue
            safe_slug = "".join(ch if ch.isalnum() else "_" for ch in query.lower())[:40]
            out_img = w_dir / f"wiki_{safe_slug}.png"
            raw_path = w_dir / f"raw_{safe_slug}.tmp"
            raw_path.write_bytes(img_resp.content)
            try:
                im = Image.open(raw_path).convert("RGB")
                # Normalize into 1920x1080 dark canvas with attribution badge
                canvas = Image.new("RGB", (1920, 1080), (14, 17, 24))
                im.thumbnail((1560, 860), Image.Resampling.LANCZOS)
                px = (1920 - im.width) // 2
                py = (1080 - im.height) // 2 - 20
                canvas.paste(im, (px, py))
                draw = ImageDraw.Draw(canvas, "RGBA")
                credit = f"Wikimedia Commons · {lic}"
                draw.rounded_rectangle([(1420, 1010), (1890, 1054)], radius=8, fill=(0, 0, 0, 190))
                draw.text((1436, 1020), credit[:42], fill=(220, 225, 235, 255), font=load_cjk_font(20))
                canvas.save(out_img)
                return out_img, credit
            finally:
                raw_path.unlink(missing_ok=True)
    except Exception:
        return None
    finally:
        if close_client:
            client.close()
    return None


def render_zoom_callout_png(
    frame_jpg: Path | str,
    out_png: Path | str,
    crop_box: tuple[float, float, float, float] = (0.25, 0.25, 0.65, 0.65),
    label: str = "关键现实细节",
) -> Path:
    """Create a 1920x1080 spotlight + 2.2x zoomed inset callout plate from a verified frame."""
    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base = Image.open(frame_jpg).convert("RGB").resize((1920, 1080), Image.Resampling.LANCZOS)
    dimmed = ImageEnhance.Brightness(base).enhance(0.45)

    x1 = int(crop_box[0] * 1920)
    y1 = int(crop_box[1] * 1080)
    x2 = int(crop_box[2] * 1920)
    y2 = int(crop_box[3] * 1080)

    # Restore full brightness inside target crop box + draw gold highlight border
    focus_patch = base.crop((x1, y1, x2, y2))
    dimmed.paste(focus_patch, (x1, y1))
    draw = ImageDraw.Draw(dimmed, "RGBA")
    draw.rectangle([(x1, y1), (x2, y2)], outline=(245, 196, 81, 255), width=5)

    # Place magnified inset on right side
    inset_w, inset_h = 640, 360
    zoomed = focus_patch.resize((inset_w, inset_h), Image.Resampling.LANCZOS)
    ix, iy = 1220, 140
    dimmed.paste(zoomed, (ix, iy))
    draw.rectangle([(ix, iy), (ix + inset_w, iy + inset_h)], outline=(245, 196, 81, 255), width=6)
    lbl_font = load_cjk_font(28)
    lbl_text = label[:16]
    tb = draw.textbbox((0, 0), lbl_text, font=lbl_font)
    pill_w = max(240, min(inset_w, (tb[2] - tb[0]) + 40))
    draw.rounded_rectangle([(ix, iy - 56), (ix + pill_w, iy - 6)], radius=10, fill=(245, 196, 81, 248))
    draw.text((ix + 18, iy - 46), lbl_text, fill=(17, 21, 29, 255), font=lbl_font)
    dimmed.save(out_path)
    return out_path


def run_render_assets(
    spec: EpisodeSpecFile,
    plan: EditPlan,
    verified_events: list[VerifiedEvent],
    shots: list[ShotInfo],
    tts_boundaries: dict[str, list[dict]],
    work_dir: Path | str,
    offline_images: bool = False,
) -> EditPlan:
    """Execute Stage 5 rendering of transparent X-Ray cards, subtitle PNGs, and reference inserts."""
    w_dir = Path(work_dir)
    cards_dir = w_dir / "assets" / "cards"
    subs_dir = w_dir / "assets" / "subs"
    inserts_dir = w_dir / "assets" / "inserts"
    for d in (cards_dir, subs_dir, inserts_dir):
        d.mkdir(parents=True, exist_ok=True)

    event_by_id = {ev.fact_id: ev for ev in verified_events}
    event_by_beat = {ev.beat_id: ev for ev in verified_events if ev.beat_id}
    shot_by_id = {s.shot_id: s for s in shots}

    # Pre-render X-Ray cards using one Playwright session when Chromium is cached
    rendered_cards: dict[str, str] = {}
    chrome_bin = _find_cached_chrome()
    pw_ctx = None
    browser = None
    if chrome_bin is not None and DEFAULT_TEMPLATE_PATH.exists():
        try:
            from playwright.sync_api import sync_playwright
            pw_ctx = sync_playwright().start()
            browser = pw_ctx.chromium.launch(executable_path=str(chrome_bin), headless=True)
        except Exception:
            browser = None

    try:
        for seg in plan.segments:
            ev = event_by_beat.get(seg.beat_id) if seg.beat_id else None
            seg_card_ev = ev
            # 1. Render X-Ray cards
            for idx, ov in enumerate(seg.overlays):
                if ov.kind != "xray_card":
                    continue
                fact_id = ov.asset_id.replace("pause_card_", "").replace("card_", "")
                matched_ev = event_by_id.get(fact_id) or ev
                if matched_ev is not None:
                    seg_card_ev = matched_ev
                card_png = cards_dir / f"{seg.seg_id}_{idx:02d}_{ov.asset_id}.png"
                if card_png.as_posix() not in rendered_cards:
                    title = matched_ev.card_title if matched_ev else "现实细节拆解"
                    body = matched_ev.card_body if matched_ev else seg.narration_text[:60]
                    src = matched_ev.source_url if matched_ev else spec.series.title_zh
                    badge = matched_ev.card_badge if matched_ev else "现实考据"
                    scorecard = matched_ev.scorecard if matched_ev else None

                    if browser is not None:
                        html_str = _build_card_html(badge, title, body, src, scorecard, DEFAULT_TEMPLATE_PATH)
                        page = browser.new_page(viewport={"width": 780, "height": 240})
                        page.set_content(html_str)
                        page.screenshot(path=str(card_png), omit_background=True)
                        page.close()
                    else:
                        _render_card_pillow_fallback(badge, title, body, src, scorecard, card_png)
                    rendered_cards[card_png.as_posix()] = str(card_png)
                ov.png_path = str(card_png)

            # 2. Generate visual insert for PAUSE_TEARDOWN (Wikimedia CC or zoom callout)
            if seg.mode == EditorialMode.PAUSE_TEARDOWN and not seg.visual_insert_path:
                insert_path: Optional[Path] = None
                if not offline_images and seg_card_ev and seg_card_ev.wiki_query:
                    wiki_res = fetch_wikimedia_cc_image(seg_card_ev.wiki_query, inserts_dir)
                    if wiki_res:
                        insert_path = wiki_res[0]
                if insert_path is None:
                    sh = shot_by_id.get(seg_card_ev.exact_shot_id) if seg_card_ev else (shots[0] if shots else None)
                    if sh and sh.keyframe_path and Path(sh.keyframe_path).exists():
                        zoom_path = inserts_dir / f"{seg.seg_id}_zoom.png"
                        render_zoom_callout_png(
                            sh.keyframe_path,
                            zoom_path,
                            label=(seg_card_ev.card_title[:20] if seg_card_ev else "细节放大"),
                        )
                        insert_path = zoom_path
                if insert_path is not None:
                    seg.visual_insert_path = str(insert_path)

            # 3. Render Chinese TTS subtitle strips as transparent PNG overlays
            seg_bounds = tts_boundaries.get(seg.seg_id, [])
            if not seg_bounds and seg.narration_text.strip():
                seg_bounds = [
                    {"start_sec": 0.0, "end_sec": max(1.0, seg.tts_duration_sec or seg.duration - 0.3), "text": seg.narration_text}
                ]
            for s_idx, b in enumerate(seg_bounds):
                sub_png = subs_dir / f"{seg.seg_id}_sub_{s_idx:02d}.png"
                render_subtitle_strip_png(str(b["text"]), sub_png)
                seg.overlays.append(
                    OverlayAssetSpec(
                        asset_id=f"sub_{seg.seg_id}_{s_idx:02d}",
                        png_path=str(sub_png),
                        start_sec=float(b["start_sec"]),
                        end_sec=float(b["end_sec"]),
                        x=0,
                        y=920,
                        kind="subtitle",
                    )
                )
    finally:
        if browser is not None:
            browser.close()
        if pw_ctx is not None:
            pw_ctx.stop()

    (w_dir / "edit_plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    return plan
