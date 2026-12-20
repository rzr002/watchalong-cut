from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Optional

import cv2
from PIL import Image, ImageDraw
from scenedetect import AdaptiveDetector, detect

from src.models import BeatInfo, ShotInfo, SubtitleCue
from src.s01_ingest import probe_media
from src.utils import load_cjk_font

SRT_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)
HTML_TAG_RE = re.compile(r"<[^>]+>")


def _ts_to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def _fmt_hms(sec: float) -> str:
    total_ms = int(round(sec * 1000))
    s_tot, ms = divmod(total_ms, 1000)
    m_tot, s = divmod(s_tot, 60)
    h, m = divmod(m_tot, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms // 100}"


def parse_srt(srt_path: Path | str) -> list[SubtitleCue]:
    """Parse an SRT subtitle file into cleaned SubtitleCue records."""
    raw = Path(srt_path).read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        return []
    blocks = re.split(r"\r?\n\s*\r?\n", raw)
    cues: list[SubtitleCue] = []
    idx_counter = 1
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if not lines:
            continue
        time_idx = next((i for i, ln in enumerate(lines) if SRT_TIME_RE.search(ln)), None)
        if time_idx is None:
            continue
        m = SRT_TIME_RE.search(lines[time_idx])
        assert m is not None
        start_s = _ts_to_sec(m.group(1), m.group(2), m.group(3), m.group(4))
        end_s = _ts_to_sec(m.group(5), m.group(6), m.group(7), m.group(8))
        text = " ".join(lines[time_idx + 1 :])
        text = HTML_TAG_RE.sub("", text).strip()
        if end_s <= start_s:
            end_s = start_s + 0.1
        cues.append(SubtitleCue(index=idx_counter, start_sec=round(start_s, 3), end_sec=round(end_s, 3), text=text))
        idx_counter += 1
    return cues


def detect_shots(video_path: Path | str) -> list[ShotInfo]:
    """Detect shot boundaries via PySceneDetect AdaptiveDetector with graceful single-shot fallback."""
    path = Path(video_path)
    probe = probe_media(path)
    scene_list = detect(str(path), AdaptiveDetector(adaptive_threshold=3.0, min_scene_len=15))

    if not scene_list:
        return [
            ShotInfo(
                shot_id=1,
                start_sec=0.0,
                end_sec=round(probe.duration_sec, 3),
                duration_sec=round(probe.duration_sec, 3),
            )
        ]

    shots: list[ShotInfo] = []
    for i, (start_tc, end_tc) in enumerate(scene_list, start=1):
        s_sec = round(float(start_tc.seconds), 3)
        e_sec = round(float(end_tc.seconds), 3)
        if e_sec <= s_sec:
            continue
        shots.append(
            ShotInfo(
                shot_id=i,
                start_sec=s_sec,
                end_sec=e_sec,
                duration_sec=round(e_sec - s_sec, 3),
            )
        )
    return shots or [
        ShotInfo(
            shot_id=1,
            start_sec=0.0,
            end_sec=round(probe.duration_sec, 3),
            duration_sec=round(probe.duration_sec, 3),
        )
    ]


def _merge_utterance_spans(cues: list[SubtitleCue], min_gap_sec: float) -> list[tuple[float, float]]:
    if not cues:
        return []
    ordered = sorted(cues, key=lambda c: c.start_sec)
    spans: list[tuple[float, float]] = [(ordered[0].start_sec, ordered[0].end_sec)]
    for cue in ordered[1:]:
        prev_s, prev_e = spans[-1]
        if cue.start_sec - prev_e < min_gap_sec:
            spans[-1] = (prev_s, max(prev_e, cue.end_sec))
        else:
            spans.append((cue.start_sec, cue.end_sec))
    return spans


def _inside_any_span(t: float, spans: list[tuple[float, float]], eps: float = 0.01) -> bool:
    return any(s + eps < t < e - eps for s, e in spans)


def group_dialogue_beats(
    shots: list[ShotInfo],
    cues: list[SubtitleCue],
    total_duration_sec: float,
    min_gap_sec: float = 0.60,
    max_beat_sec: float = 42.0,
    min_beat_sec: float = 6.0,
) -> list[BeatInfo]:
    """Group shots + subtitles into atomic beats without ever splitting inside an utterance."""
    if total_duration_sec <= 0.0:
        return []

    spans = _merge_utterance_spans(cues, min_gap_sec=min_gap_sec)
    candidates: set[float] = set()

    for i in range(len(spans) - 1):
        mid_gap = round((spans[i][1] + spans[i + 1][0]) / 2.0, 3)
        if 0.0 < mid_gap < total_duration_sec:
            candidates.add(mid_gap)

    if spans and spans[0][0] >= min_beat_sec:
        candidates.add(round(max(0.5, spans[0][0] - 0.2), 3))
    if spans and (total_duration_sec - spans[-1][1]) >= min_beat_sec:
        candidates.add(round(min(total_duration_sec - 0.2, spans[-1][1] + 0.2), 3))

    for sh in shots:
        if 0.0 < sh.start_sec < total_duration_sec and not _inside_any_span(sh.start_sec, spans):
            candidates.add(round(sh.start_sec, 3))

    sorted_cands = sorted(candidates)
    boundaries = [0.0]
    cur = 0.0
    while cur + max_beat_sec < total_duration_sec:
        in_window = [t for t in sorted_cands if cur + min_beat_sec <= t <= cur + max_beat_sec]
        if in_window:
            nxt = in_window[-1]
        else:
            after = [t for t in sorted_cands if t > cur + 0.5]
            if after:
                nxt = after[0]
            else:
                break
        boundaries.append(nxt)
        cur = nxt
    if total_duration_sec - boundaries[-1] > 0.05:
        boundaries.append(round(total_duration_sec, 3))
    else:
        boundaries[-1] = round(total_duration_sec, 3)

    beats: list[BeatInfo] = []
    scene_num = 1
    prev_has_speech = False
    for idx in range(len(boundaries) - 1):
        b_start = round(boundaries[idx], 3)
        b_end = round(boundaries[idx + 1], 3)
        if b_end <= b_start:
            continue
        overlapping_shots = [sh.shot_id for sh in shots if sh.end_sec > b_start and sh.start_sec < b_end]
        overlapping_cues = [c for c in cues if c.end_sec > b_start and c.start_sec < b_end]
        dialogue_text = " ".join(c.text for c in overlapping_cues).strip()
        has_speech = bool(dialogue_text)
        if idx > 0 and ((not has_speech and prev_has_speech) or (b_end - b_start >= 15.0 and not has_speech)):
            scene_num += 1
        prev_has_speech = has_speech
        beats.append(
            BeatInfo(
                beat_id=f"beat_{idx + 1:04d}",
                scene_id=f"scene_{scene_num:03d}",
                start_sec=b_start,
                end_sec=b_end,
                duration_sec=round(b_end - b_start, 3),
                shot_ids=overlapping_shots,
                dialogue_text=dialogue_text,
                has_dialogue=has_speech,
            )
        )
    return beats


def render_contact_sheets(
    video_path: Path | str,
    shots: list[ShotInfo],
    beats: list[BeatInfo],
    out_dir: Path | str,
    cols: int = 5,
    rows: int = 5,
    tile_w: int = 320,
    tile_h: int = 180,
) -> list[Path]:
    """Extract midpoint frame per shot, stamp shot/timestamp via Pillow, and pack into 5x5 JPG grids."""
    grids_dir = Path(out_dir) / "grids"
    frames_dir = Path(out_dir) / "shot_frames"
    grids_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    font = load_cjk_font(15)
    tiles: list[tuple[int, Image.Image]] = []
    try:
        for sh in shots:
            mid = (sh.start_sec + sh.end_sec) / 2.0
            cap.set(cv2.CAP_PROP_POS_MSEC, mid * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, sh.start_sec * 1000.0))
                ok, frame = cap.read()
            if ok and frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            else:
                pil_img = Image.new("RGB", (tile_w, tile_h), (18, 22, 28))

            keyframe_path = frames_dir / f"shot_{sh.shot_id:04d}.jpg"
            pil_img.save(keyframe_path, quality=88)
            sh.keyframe_path = str(keyframe_path)

            labeled = pil_img.copy()
            draw = ImageDraw.Draw(labeled, "RGBA")
            draw.rectangle([(4, 4), (tile_w - 4, 28)], fill=(0, 0, 0, 175))
            draw.text((10, 7), f"#{sh.shot_id:04d} | {_fmt_hms(mid)}", fill=(255, 220, 110, 255), font=font)
            tiles.append((sh.shot_id, labeled))
    finally:
        cap.release()

    per_grid = cols * rows
    grid_paths: list[Path] = []
    shot_to_grid: dict[int, str] = {}
    for g_idx in range(0, len(tiles), per_grid):
        chunk = tiles[g_idx : g_idx + per_grid]
        grid_rows = max(1, (len(chunk) + cols - 1) // cols)
        canvas = Image.new("RGB", (cols * tile_w, grid_rows * tile_h), (12, 14, 18))
        for cell_idx, (shot_id, tile_img) in enumerate(chunk):
            r_i, c_i = divmod(cell_idx, cols)
            canvas.paste(tile_img, (c_i * tile_w, r_i * tile_h))
        g_path = grids_dir / f"grid_{(g_idx // per_grid) + 1:03d}.jpg"
        canvas.save(g_path, quality=90)
        grid_paths.append(g_path)
        for shot_id, _ in chunk:
            shot_to_grid[shot_id] = str(g_path)

    for beat in beats:
        if beat.shot_ids:
            beat.contact_sheet_path = shot_to_grid.get(beat.shot_ids[0])
        elif grid_paths:
            beat.contact_sheet_path = str(grid_paths[0])

    return grid_paths


def run_index_grids(
    proxy_or_video: Path | str,
    srt_path: Path | str,
    work_dir: Path | str,
    min_gap_sec: float = 0.60,
) -> tuple[list[ShotInfo], list[BeatInfo], list[Path]]:
    """Run Stage 2 shot detection, dialogue-bound beat grouping, and Pillow contact sheet generation."""
    w_dir = Path(work_dir)
    w_dir.mkdir(parents=True, exist_ok=True)
    probe = probe_media(proxy_or_video)
    shots = detect_shots(proxy_or_video)
    cues = parse_srt(srt_path)
    beats = group_dialogue_beats(shots, cues, probe.duration_sec, min_gap_sec=min_gap_sec)
    grids = render_contact_sheets(proxy_or_video, shots, beats, w_dir)

    (w_dir / "shots.json").write_text(
        json.dumps([s.model_dump() for s in shots], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (w_dir / "scene_blocks.json").write_text(
        json.dumps([b.model_dump() for b in beats], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return shots, beats, grids
