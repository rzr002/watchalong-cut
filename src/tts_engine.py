from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import re
import struct
import subprocess
from typing import Optional
import wave

import edge_tts
from pydantic import BaseModel


class TTSSubtitleBoundary(BaseModel):
    start_sec: float
    end_sec: float
    text: str


def probe_audio_duration(audio_path: Path | str) -> float:
    """Measure exact audio duration in seconds via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        str(audio_path),
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    data = json.loads(proc.stdout)
    return float(data.get("format", {}).get("duration") or 0.0)


def _split_clauses(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=[，。！？；,.!?;])\s*", text.strip()) if p.strip()]
    if not parts:
        return [text.strip()] if text.strip() else []
    # Merge tiny trailing punctuation chunks
    merged: list[str] = []
    for p in parts:
        if merged and len(p) <= 3:
            merged[-1] += p
        else:
            merged.append(p)
    return merged


def _write_stub_wav(text: str, out_wav: Path, chars_per_sec: float = 5.2) -> tuple[Path, float, list[TTSSubtitleBoundary]]:
    """Deterministic offline WAV generator paced to Chinese character length (for offline tests/mock runs)."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    clauses = _split_clauses(text) or [text]
    total_chars = max(6, sum(len(c) for c in clauses))
    duration = round(max(1.2, total_chars / chars_per_sec), 3)

    sr = 48000
    n_samples = int(duration * sr)
    amp = 5500
    freq = 210.0
    frames = bytearray()
    for i in range(n_samples):
        # Soft speech-like amplitude modulation
        env = 0.5 + 0.5 * math.sin(2.0 * math.pi * 3.5 * (i / sr))
        val = int(amp * env * math.sin(2.0 * math.pi * freq * (i / sr)))
        frames.extend(struct.pack("<h", val))

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))

    boundaries: list[TTSSubtitleBoundary] = []
    cur = 0.0
    for c in clauses:
        c_dur = duration * (len(c) / total_chars)
        boundaries.append(
            TTSSubtitleBoundary(
                start_sec=round(cur, 3),
                end_sec=round(min(duration, cur + c_dur), 3),
                text=c,
            )
        )
        cur += c_dur
    return out_wav, duration, boundaries


PUNCT_ENDS = ("，", "。", "！", "？", "；", ",", ".", "!", "?", ";")


def group_word_boundaries(
    word_events: list[tuple[float, float, str]],
    max_chars: int = 18,
) -> list[TTSSubtitleBoundary]:
    """Group word/sentence boundaries into readable Chinese subtitle strips without dangling punctuation."""
    if not word_events:
        return []

    clauses: list[TTSSubtitleBoundary] = []
    buf_txt = ""
    buf_start = word_events[0][0]
    buf_end = word_events[0][1]
    for s_t, e_t, tok in word_events:
        tok_clean = tok.strip()
        if not tok_clean:
            continue
        ends_punct = buf_txt.endswith(PUNCT_ENDS)
        if buf_txt and (ends_punct or len(buf_txt) + len(tok_clean) > max_chars):
            # If overflowing mid-clause and buffer contains an internal punctuation break, split there instead
            if not ends_punct:
                last_p = max((buf_txt.rfind(p) for p in PUNCT_ENDS), default=-1)
                if last_p >= 4 and last_p < len(buf_txt) - 1:
                    head = buf_txt[: last_p + 1].strip()
                    tail = buf_txt[last_p + 1 :].strip()
                    ratio = len(head) / max(1, len(buf_txt))
                    split_t = round(buf_start + (buf_end - buf_start) * ratio, 3)
                    clauses.append(TTSSubtitleBoundary(start_sec=round(buf_start, 3), end_sec=split_t, text=head))
                    buf_txt = f"{tail}{tok_clean}" if not tail.isascii() else f"{tail} {tok_clean}".strip()
                    buf_start = split_t
                    buf_end = max(split_t + 0.15, e_t)
                    continue
            clauses.append(TTSSubtitleBoundary(start_sec=round(buf_start, 3), end_sec=round(buf_end, 3), text=buf_txt))
            buf_txt = tok_clean
            buf_start = s_t
            buf_end = e_t
        else:
            buf_txt = f"{buf_txt}{tok_clean}" if not buf_txt.isascii() else f"{buf_txt} {tok_clean}".strip()
            buf_end = max(buf_end, e_t)
    if buf_txt:
        clauses.append(TTSSubtitleBoundary(start_sec=round(buf_start, 3), end_sec=round(buf_end, 3), text=buf_txt))
    return clauses


async def _edge_tts_async(
    text: str,
    out_mp3: Path,
    voice: str,
    rate: str,
) -> list[TTSSubtitleBoundary]:
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    word_events: list[tuple[float, float, str]] = []

    with out_mp3.open("wb") as f:
        async for chunk in comm.stream():
            ctype = chunk.get("type")
            if ctype == "audio":
                f.write(chunk["data"])
            elif ctype in ("WordBoundary", "SentenceBoundary"):
                offset_s = float(chunk.get("offset", 0)) / 10_000_000.0
                dur_s = float(chunk.get("duration", 0)) / 10_000_000.0
                txt = str(chunk.get("text", "")).strip()
                if txt:
                    word_events.append((offset_s, offset_s + max(0.15, dur_s), txt))

    return group_word_boundaries(word_events, max_chars=18)


def synthesize_speech(
    text: str,
    out_path: Path | str,
    engine: str = "edge",
    voice: str = "zh-CN-YunxiNeural",
    rate: str = "+8%",
    allow_offline_fallback: bool = True,
) -> tuple[Path, float, list[TTSSubtitleBoundary]]:
    """Synthesize Chinese narration and return (audio_path, duration_sec, subtitle_boundaries)."""
    clean_text = text.strip()
    target = Path(out_path)
    if not clean_text:
        return _write_stub_wav("。", target.with_suffix(".wav"))

    if engine == "silent_stub":
        return _write_stub_wav(clean_text, target.with_suffix(".wav"))

    if engine == "edge":
        mp3_path = target.with_suffix(".mp3")
        try:
            boundaries = asyncio.run(_edge_tts_async(clean_text, mp3_path, voice=voice, rate=rate))
            dur = probe_audio_duration(mp3_path)
            if not boundaries:
                clauses = _split_clauses(clean_text)
                total_c = max(1, sum(len(c) for c in clauses))
                cur = 0.0
                for c in clauses:
                    cd = dur * (len(c) / total_c)
                    boundaries.append(TTSSubtitleBoundary(start_sec=round(cur, 3), end_sec=round(cur + cd, 3), text=c))
                    cur += cd
            return mp3_path, dur, boundaries
        except Exception:
            if not allow_offline_fallback:
                raise
            return _write_stub_wav(clean_text, target.with_suffix(".wav"))

    raise ValueError(f"Unsupported TTS engine '{engine}'. Supported MVP engines: edge, silent_stub.")
