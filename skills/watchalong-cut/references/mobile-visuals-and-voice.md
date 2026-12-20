# Mobile-Readable Visual Overlays & Local Apple Silicon TTS Guide

Most viewers watch long-form breakdowns on 6-inch phone screens. Visual layouts that look "dense
and informative" on a 27-inch monitor feel cramped, illegible, and annoying on mobile.

---

## 1. Mobile-First X-Ray Cards (`templates/xray_card_v3.html`)

### Anti-Patterns (What Viewers Reject)
- `14–16px` body paragraphs with 2–3 sentences inside a corner overlay.
- Multi-bullet PPT boxes stacked on freeze-frames while the narrator already says the same text.
- Visible long `https://...` URLs cluttering the card header.
- Unmasked burned-in original subtitles bleeding through behind commentary subtitles on freeze
  frames.

### Rules for High-Readability Overlays
- **Let audio carry the nuance; let visuals carry the anchor**:
  - Card title: `36px` bold, <=12 Chinese characters.
  - Card body: **1 line only**, `25px`, <=16 Chinese characters.
  - Score pills: `20px` bold (max 2 pills).
  - Hide source URLs in the rendered PNG (keep provenance URLs in `verified_events.json` and
    `review.html` instead).
- **Custom Spotlight Plates**:
  - Give at least 45% of the frame to the cleanly cropped, unclipped hero object/frame.
  - Keep left-side callouts to **at most 3 huge keyword strips (`38–40px`, <=10 chars each)**.
  - Keep all graphic elements above `y = 890` so the bottom subtitle zone (`y = 905..1080`) stays
    100% collision-free.
- **Custom Non-Overlapping Positions**:
  - If an Easter egg sits in the upper-left corner of the frame (e.g., a wall chalkboard), move the
    X-Ray card via `custom_card_pos` (e.g., `(48, 560)`) so the highlight box and card never collide.
- **Burned-In Subtitle Scrimming**:
  - Enable `cover_burned_in=True` (dark gradient scrim on bottom 175px) on **both**
    `VO_OVER_FOOTAGE` and `PAUSE_TEARDOWN` whenever the source video has hardcoded subtitles.
- **Crop Anchoring for Alternating Anti-Fingerprint Scale**:
  - When alternating `104% <-> 108%` scale-crop on `PLAY_VERBATIM`, set `crop_anchor_y: 0.85`
    rather than center-crop (`0.50`). This preserves both actor heads at the top and original
    bilingual subtitles near the bottom (`y = 940..1040`).
- **No FFmpeg `drawtext` Dependency**:
  - macOS Homebrew `ffmpeg` builds frequently omit `libfreetype`/`drawtext`. Render all cards,
    zoom callouts, and subtitles as transparent RGBA PNGs via Playwright Headless Chrome or Pillow
    and composite via standard FFmpeg `overlay`.

---

## 2. Local Human-Like Voiceover on Apple Silicon (`scripts/qwen3_tts_batch.py`)

Cloud `edge-tts` works for instant scaffolding, but 30+ minutes of robotic cadence hurts retention.

### Setup (Isolated `.venv-tts` so Core Repo Stays Lean)
```bash
uv venv .venv-tts --python 3.13
uv pip install --python .venv-tts/bin/python mlx-audio soundfile
```

### Batch Synthesis with SHA-256 Caching & Broadcast Mastering
```bash
.venv-tts/bin/python scripts/qwen3_tts_batch.py work/<ep>/tts_jobs.json work/<ep>/tts dylan
```
- **Model**: `mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit` (~3.1 GB local cache, loads in
  ~5–10s, runs ~0.6–1.2x realtime on Apple M4 Metal at $0 API cost).
- **Caching**: Keys each segment by SHA-256 of `(text, speaker, instruct, model_id)` so editing 2
  lines only re-synthesizes those 2 WAVs.
- **Mastering Chain**: `highpass=f=75,acompressor=threshold=-20dB:ratio=2.5:attack=15:release=180,loudnorm=I=-15:TP=-1.5:LRA=9`
  outputting `48kHz stereo pcm_s16le`.

### Zero-Whisper Subtitle Alignment (RMS Silence-Valley Snapping)
When using local TTS that does not emit word timestamps, split each narration into single-line
clauses (<=21 chars), estimate proportional clause boundaries weighted by punctuation pauses, and
snap each cut to the lowest 20ms RMS energy valley within `±0.45s` of the estimate. Subtitles land
cleanly on the speaker's actual breaths in milliseconds of CPU time.
