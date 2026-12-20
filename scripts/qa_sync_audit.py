#!/usr/bin/env python3
"""Deterministic A/V sync, loudness, and frame-montage auditor for Split-Master renders.

Usage:
    uv run python scripts/qa_sync_audit.py outputs/my_episode_final.mp4 \
        --plan work/my_episode/edit_plan.json \
        --segs-dir work/my_episode/segs \
        --montage work/my_episode/qa_montage.jpg
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw


def _load_mono_8k(cmd: list[str]) -> np.ndarray:
    raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    return arr - float(arr.mean()) if len(arr) else arr


def audit_mp4(
    mp4_path: Path,
    plan_path: Path | None = None,
    segs_dir: Path | None = None,
    montage_path: Path | None = None,
) -> dict[str, object]:
    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(mp4_path)],
            text=True,
        )
    )
    v_st = next(s for s in probe["streams"] if s["codec_type"] == "video")
    a_st = next(s for s in probe["streams"] if s["codec_type"] == "audio")
    v_dur, a_dur = float(v_st["duration"]), float(a_st["duration"])
    v_start, a_start = float(v_st["start_time"]), float(a_st["start_time"])

    vd = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", str(mp4_path), "-vn", "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    mean_db = max_db = None
    for line in vd.stderr.splitlines():
        if "mean_volume:" in line:
            mean_db = line.split("mean_volume:")[-1].strip()
        if "max_volume:" in line:
            max_db = line.split("max_volume:")[-1].strip()

    report: dict[str, object] = {
        "file": str(mp4_path),
        "size_mb": round(int(probe["format"]["size"]) / (1024 * 1024), 2),
        "video_codec": v_st["codec_name"],
        "pix_fmt": v_st["pix_fmt"],
        "resolution": f"{v_st['width']}x{v_st['height']}",
        "avg_frame_rate": v_st["avg_frame_rate"],
        "nb_frames": int(v_st.get("nb_frames", 0)),
        "video_start_sec": v_start,
        "audio_start_sec": a_start,
        "start_offset_sec": round(v_start - a_start, 6),
        "video_dur_sec": v_dur,
        "audio_dur_sec": a_dur,
        "dur_diff_sec": round(v_dur - a_dur, 6),
        "mean_volume": mean_db,
        "max_volume": max_db,
        "sync_pass": (
            abs(v_dur - a_dur) <= 0.04
            and abs(v_start - a_start) <= 0.01
            and v_st["avg_frame_rate"] == "30/1"
        ),
    }

    if plan_path and plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        segs = plan.get("segments", [])
        seg_starts: dict[str, tuple[float, float, dict]] = {}
        t_cur = 0.0
        sum_frames = 0
        sum_wav_samples = 0
        worst_diff = 0.0
        worst_sid = ""
        for s in segs:
            sid = s["seg_id"]
            nf = max(1, int(round(s["duration"] * 30)))
            seg_starts[sid] = (t_cur, nf / 30.0, s)
            t_cur += nf / 30.0
            sum_frames += nf
            if segs_dir:
                wp = segs_dir / f"{sid}.wav"
                if wp.exists():
                    with wave.open(str(wp), "rb") as w:
                        ws = w.getnframes()
                        wd = ws / w.getframerate()
                    sum_wav_samples += ws
                    diff = (nf / 30.0) - wd
                    if abs(diff) > abs(worst_diff):
                        worst_diff, worst_sid = diff, sid

        report["plan_frames"] = sum_frames
        report["frame_count_exact"] = (int(v_st.get("nb_frames", 0)) == sum_frames)
        if sum_wav_samples:
            report["sum_seg_drift_sec"] = round((sum_frames / 30.0) - (sum_wav_samples / 48000.0), 6)
            report["worst_seg_drift"] = {"seg_id": worst_sid, "diff_sec": round(worst_diff, 6)}

        # Cross-correlation spot check at early / mid / late segments
        if segs_dir and segs:
            cands = [s for s in segs if s["duration"] >= 3.0 and (segs_dir / f"{s['seg_id']}.wav").exists()]
            if cands:
                picks = [cands[0], cands[len(cands) // 2], cands[-1]]
                xcorr_results = []
                for s in picks:
                    sid = s["seg_id"]
                    out_t, out_d, _ = seg_starts[sid]
                    ref = _load_mono_8k(["ffmpeg", "-v", "error", "-i", str(segs_dir / f"{sid}.wav"), "-ac", "1", "-ar", "8000", "-f", "s16le", "-"])
                    act = _load_mono_8k(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, out_t - 0.5):.3f}", "-t", f"{out_d + 1.0:.3f}", "-i", str(mp4_path), "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"])
                    win_n = min(len(ref), 24000)
                    if win_n > 100 and len(act) >= win_n and float(np.std(ref[:win_n])) > 1e-3:
                        tmpl = ref[:win_n]
                        n_fft = 1 << (len(act) + len(tmpl) - 1).bit_length()
                        cc = np.fft.irfft(np.fft.rfft(act, n_fft) * np.conj(np.fft.rfft(tmpl, n_fft)), n_fft)
                        best_i = int(np.argmax(cc[: len(act) - len(tmpl) + 1]))
                        drift_ms = ((max(0.0, out_t - 0.5) + best_i / 8000.0) - out_t) * 1000.0
                        xcorr_results.append({"seg_id": sid, "out_sec": round(out_t, 2), "drift_ms": round(drift_ms, 2)})
                report["xcorr_spot_checks"] = xcorr_results

        if montage_path and segs:
            montage_path.parent.mkdir(parents=True, exist_ok=True)
            idxs = sorted(set(np.linspace(0, len(segs) - 1, min(12, len(segs)), dtype=int).tolist()))
            tiles = []
            tmp_jpg = montage_path.parent / ".qa_tmp_frame.jpg"
            try:
                for i in idxs:
                    sid = segs[i]["seg_id"]
                    t0, d, _ = seg_starts[sid]
                    ts = t0 + d * 0.5
                    subprocess.run(
                        ["ffmpeg", "-y", "-v", "error", "-ss", f"{ts:.3f}", "-i", str(mp4_path), "-frames:v", "1", "-q:v", "2", str(tmp_jpg)],
                        check=True,
                    )
                    im = Image.open(tmp_jpg).convert("RGB").resize((640, 360), Image.Resampling.LANCZOS)
                    dr = ImageDraw.Draw(im, "RGBA")
                    dr.rectangle([(0, 0), (340, 30)], fill=(0, 0, 0, 190))
                    dr.text((8, 7), f"{sid} @{int(ts // 60):02d}:{ts % 60:05.2f}", fill=(255, 220, 110, 255))
                    tiles.append(im)
            finally:
                tmp_jpg.unlink(missing_ok=True)
            cols = min(4, max(1, len(tiles)))
            rows = (len(tiles) + cols - 1) // cols
            grid = Image.new("RGB", (640 * cols, 360 * rows), (12, 14, 18))
            for i, im in enumerate(tiles):
                grid.paste(im, ((i % cols) * 640, (i // cols) * 360))
            grid.save(montage_path, quality=90)
            report["montage_path"] = str(montage_path)

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit A/V drift, loudness, and visual montage of a watchalong-cut MP4.")
    parser.add_argument("mp4", help="Final rendered MP4 path")
    parser.add_argument("--plan", default=None, help="Optional edit_plan.json path")
    parser.add_argument("--segs-dir", default=None, help="Optional segs/ directory containing per-segment WAVs")
    parser.add_argument("--montage", default=None, help="Optional output path for contact-sheet montage JPG")
    args = parser.parse_args()

    res = audit_mp4(
        Path(args.mp4),
        plan_path=Path(args.plan) if args.plan else None,
        segs_dir=Path(args.segs_dir) if args.segs_dir else None,
        montage_path=Path(args.montage) if args.montage else None,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("sync_pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
