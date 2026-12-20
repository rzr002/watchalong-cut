---
name: watchalong-cut
description: >
  End-to-end AI watch-along and film/TV breakdown video editing workflow and zero-drift Split-Master
  FFmpeg pipeline (50-70% original acting + 30-50% commentary, verified Easter-egg X-Ray cards,
  compliance filters, local Apple Silicon Qwen3-TTS voiceover, and offline browser review.html).
  Use this skill whenever the user wants to build or run an automated movie/TV watch-along cut,
  film breakdown (拉片 / 影视陪看 / 深度解说剪辑), fix FFmpeg multi-segment A/V drift, design
  mobile-readable video breakdown overlays, replace robotic TTS with local Qwen3-TTS, or enforce
  first-time-viewer zero-spoiler narration and platform compliance gates.
---

# watchalong-cut

A distilled engineering and editorial skill for turning full-length TV episodes or films into
synced, spoiler-safe watch-along breakdowns (**50–70% high-tension original acting + 30–50%
fact-checked commentary and X-Ray detail cards**) without opening Premiere, DaVinci Resolve, or
CapCut.

Everything in this skill comes from three complete end-to-end 35–41 minute production renders
(`v1` → `v2` → `v3`) and real failure modes diagnosed and fixed with automated tests and audio
cross-correlation measurements.

---

## When to Load Which Reference

Keep context lean — read only the reference file needed for your active stage:

- **Audio/video sync, FFmpeg filters, 5.1/2.0 audio separation, or `qa_sync_audit.py`**: read [references/split-master-sync.md](references/split-master-sync.md).
- **Script writing, first-time-viewer spoiler prevention, cutting boring scenes, or Easter-egg fact checking**: read [references/narrative-and-pacing.md](references/narrative-and-pacing.md).
- **X-Ray card layout, phone-readable typography, burned-in subtitle scrimming, or local MLX Qwen3-TTS**: read [references/mobile-visuals-and-voice.md](references/mobile-visuals-and-voice.md).
- **Platform compliance filters, banned ASR lexicons, and honest boundaries of AI editing**: read [references/compliance-and-limits.md](references/compliance-and-limits.md).

---

## 6-Stage Pipeline Overview

```text
Source MKV/MP4 + episode_spec.yaml
  ├── [s01] Ingest: ffprobe + 5.1 FC center-channel dialogue extract (or 2.0 BandIt/fallback) + 480p proxy + SRT
  ├── [s02] Index: PySceneDetect shot boundaries + dialogue-safe beat clustering + 5x5 timecoded contact sheets
  ├── [s03] Ground: Primary-source Easter-egg / prop research + visual frame verification (checkpointed, 429-safe)
  ├── [s04] Plan & Voice: Beat scoring, duration budget solver, zero-spoiler gate, local Qwen3-TTS or edge-tts
  ├── [s05] Render Assets: Mobile-readable X-Ray PNG cards (Headless Chrome / Pillow) + valley-aligned subtitle PNGs
  └── [s06] Split-Master Assemble: Frame-exact video MP4 + sample-exact 48kHz PCM WAV -> single AAC mux -> review.html
```

### Standard CLI Commands

Run a 30-second offline verification with zero API keys and zero copyrighted media:

```bash
uv sync
uv run python run_episode.py --demo
uv run pytest -q
```

Run an 8-minute vertical slice on your own local media before committing to a full episode:

```bash
uv run python run_episode.py --spec episode_spec.yaml --slice-end 00:08:00
```

Hot-rerender a single segment in seconds after editing `work/<episode_id>/edit_plan.json`:

```bash
uv run python run_episode.py --spec episode_spec.yaml --rerender-seg <seg_id>
```

Audit final A/V drift, loudness, and spot-check frames:

```bash
uv run python scripts/qa_sync_audit.py outputs/<episode>_final.mp4 \
  --plan work/<episode>/edit_plan.json \
  --segs-dir work/<episode>/segs \
  --montage work/<episode>/qa_montage.jpg
```

---

## Five Hard-Won Rules (Do Not Skip)

### 1. Always Use Split-Master Assembly — Never Concat Per-Segment AAC
Concatenating 200–330 individually AAC-encoded segments silently accumulates `-500ms+` A/V drift
and introduces `+21.33ms` AAC priming offsets (`1024 / 48000s`). Always snap every segment to
exact integer video frames (`n_frames = round(dur * 30)`) and exact PCM audio samples
(`exact_samples = n_frames * 1600` at 48 kHz), join video with `-f concat -c:v copy`, join PCM
WAVs byte-for-byte in Python `wave`, and run **one single AAC encode at the end**. Always place
`aresample=48000` *before* `asetrate=48000*<pitch>` so 44.1 kHz sources never speed up by +8.8%.
Details: [references/split-master-sync.md](references/split-master-sync.md).

### 2. Write Strictly for a First-Time Viewer (Zero Omniscient Spoilers)
LLMs naturally slip into essay-style omniscient narration: calling a mystery character by name
before the reveal, or spoiling callbacks #2 and #3 while explaining a prop at minute 4. Treat every
viewer as watching blind:
- Introduce every character with a one-line role hook when they first appear on screen.
- Never reference future scenes, future episodes, or later callbacks before those shots play.
- Cut dry, repetitive domestic/exposition dialogue down to a 1–2 sentence VO summary and preserve
  high-tension acting scenes at full strength.
- Enforce a programmatic `_assert_zero_spoilers()` check before synthesis so accidental leaks fail
  loudly instead of burning 15 minutes of TTS.
Details: [references/narrative-and-pacing.md](references/narrative-and-pacing.md).

### 3. Design Overlays for a 6-Inch Phone Screen — Not a Slide Deck
Small-font bullet walls and long paragraphs look cluttered on desktop and become unreadable on
mobile. Let the voice carry the full story; keep on-screen text scannable in under 2 seconds:
- X-Ray cards (`templates/xray_card_v3.html`): `36px` bold title + one `25px` takeaway line
  (<=16 Chinese characters) + `20px` score pills, with raw URLs hidden from the video frame.
- Custom breakdown plates: at most 3 short `40px` keyword strips beside the zoomed frame.
- Apply dark gradient subtitle scrims (`cover_burned_in=True`) on **both** `VO_OVER_FOOTAGE` and
  `PAUSE_TEARDOWN` whenever the source carries burned-in subtitles, and anchor crops at
  `crop_anchor_y: 0.85` so neither actor heads nor bottom subtitles get clipped.
Details: [references/mobile-visuals-and-voice.md](references/mobile-visuals-and-voice.md).

### 4. Replace Robotic Cloud TTS with Local MLX Qwen3-TTS on Apple Silicon
Free cloud TTS (`edge-tts`) is fine for fast pipeline debugging (`--tts-engine edge`), but 30+
minutes of broadcaster cadence fatigues viewers. On Apple Silicon (M1–M4), isolate `mlx-audio`
inside `.venv-tts` and run `scripts/qwen3_tts_batch.py` (`Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit`,
SHA-256 cached per segment, mastered with `highpass=75Hz + acompressor + loudnorm=-15 LUFS`).
Align narration subtitle cuts directly to local 20ms RMS silence valleys in each WAV so captions
follow actual breaths without a Whisper pass.
Details: [references/mobile-visuals-and-voice.md](references/mobile-visuals-and-voice.md).

### 5. Respect Automated Safety Gates — And Know Where Human Editing Still Wins
Never rely on fuzzy timestamps for gore, nudity, or self-harm: inspect shot contact sheets, lock
hard `FORBIDDEN_VISUAL_SPANS` with `_assert_safe_span()`, and sanitize ASR scripts against
platform-sensitive lexicons before TTS.

Equally important: be honest with the user about what this workflow **does well** versus where it
**still feels mechanical**. The pipeline excels at deterministic ingest, scene indexing, zero-drift
assembly, verified research cards, and fast rough cuts — but comedic timing, emotional silence,
and dynamic music swells still benefit from a human editor reviewing `review.html` and refining
individual segments.
Details: [references/compliance-and-limits.md](references/compliance-and-limits.md).
