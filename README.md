<p align="center">
  <img src="docs/assets/hero-banner.png" alt="watchalong-cut — Zero-Drift Watch-Along & Film Breakdown AI Agent Skill" width="100%"/>
</p>

<p align="center">
  <strong>English</strong> · <a href="README_ZH.md">简体中文</a>
</p>

<p align="center">
  <img alt="Version" src="https://img.shields.io/badge/version-v0.1.0-0F766E?style=flat-square"/>
  <img alt="License" src="https://img.shields.io/badge/license-MIT-18181B?style=flat-square"/>
  <img alt="Python" src="https://img.shields.io/badge/python-%E2%89%A53.12-1D4ED8?style=flat-square"/>
  <img alt="Tests" src="https://img.shields.io/badge/pytest-20%20passing-0F766E?style=flat-square"/>
  <img alt="Sync" src="https://img.shields.io/badge/A%2FV%20drift-0.000s%20across%20253%20cuts-D97706?style=flat-square"/>
</p>

---

# `watchalong-cut`

**Turn a 60-minute TV episode or film into a frame-locked, spoiler-safe watch-along rough cut on Apple Silicon without touching Premiere or DaVinci.**

`watchalong-cut` is an open-source **AI Agent Skill** and Python/FFmpeg pipeline distilled from three full-length (`33–41 min`) episode renders. It preserves **50–70% original acting** alongside **30–50% fact-checked commentary**, mobile-readable X-Ray detail cards, compliance cutoffs, local Apple Silicon voiceover, and an offline browser review studio (`review.html`) with single-segment hot re-rendering.

---

## Four Ways Automated Video Breakdowns Break, and How This Pipeline Stops Them

Most scripted video-editing pipelines look fine on a 15-second clip and fall apart on a real 40-minute episode. Every guard in `watchalong-cut` exists because we hit the failure in production:

| Production Failure We Hit | Exact Root Cause | Deterministic Guard in `watchalong-cut` |
| :--- | :--- | :--- |
| **`-505 ms` lip-sync drift** by minute 41 | Concatenating 331 individually AAC-encoded MP4 clips stacks 10–51 ms frame-rounding errors plus a `+21.3 ms` priming offset; pitching `44.1 kHz` audio without resampling adds `-290 ms` lag. | **Split-Master Engine**: locks every cut to integer `30/1` fps frames and exact `1,600`-sample PCM slices (`48 kHz`), runs `aresample=48000` before pitch shift, joins PCM in Python `wave`, and encodes AAC once. |
| **Omniscient spoilers at minute 4** | LLM scripts summarize from episode knowledge, naming mystery characters early and spoiling later callbacks during a prop's first appearance. | **First-Time-Viewer Spoiler Gate**: programmatic `_assert_zero_spoilers()` rejects premature character names and forward callback keywords before TTS runs. |
| **Unreadable mobile slide-deck overlays** | `15px` card paragraphs, visible URLs, and multi-bullet text walls blur on 6-inch screens, while hardcoded source subtitles bleed through on freeze frames. | **Mobile-First Overlays**: `36px` bold card title + one `25px` line (<=16 chars), max 3 `40px` keywords on custom plates, `crop_anchor_y: 0.85`, and dark subtitle scrims on both VO and freeze frames. |
| **Robotic cloud TTS fatigue** | Free cloud broadcaster voices sound stiff over 30+ minutes and lack breath-aligned caption timing. | **Local MLX Qwen3-TTS (`scripts/qwen3_tts_batch.py`)**: SHA-256 cached local synthesis on Apple Silicon + `-15 LUFS` mastering + 20 ms RMS silence-valley subtitle snapping. |

---

## Visual Tour (100% Synthetic Demo Data & Real Measurements)

### 1. Measured Sync Proof: Naive AAC Concat vs. Split-Master v2
Direct `ffprobe` and audio cross-correlation measurements comparing our initial 331-segment render against the 253-segment Split-Master architecture (`36m44s`, `66,131` exact frames, `+0.00 ms` at `02:05`, `+0.00 ms` at `18:21`, `+0.38 ms` at `33:46`).

<p align="center">
  <img src="docs/assets/demo-split-master.png" alt="Measured A/V sync comparison: -505ms naive AAC concat vs 0.000s Split-Master" width="98%"/>
</p>

### 2. Mobile-Readable Overlays + Offline Segment Review Studio
Rendered directly by `watchalong-cut` on pure synthetic fixtures containing zero copyrighted footage and zero external CDNs. Open `review.html` locally to jump to any cut, check compliance tags, and re-render a single edited segment in seconds.

<p align="center">
  <img src="docs/assets/demo-studio-and-overlay.png" alt="Synthetic mobile-readable X-Ray overlay and live offline review.html studio" width="98%"/>
</p>

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Source MKV/MP4 + episode_spec.yaml"] --> B["s01 Ingest<br/>5.1 FC dialogue extract<br/>480p proxy + SRT"]
    B --> C["s02 Index<br/>PySceneDetect shots<br/>5x5 timecoded grids"]
    C --> D["s03 Ground<br/>Primary-source lore<br/>2-pass visual check"]
    D --> E["s04 Plan & Voice<br/>50-70% acting budget<br/>Zero-spoiler gate + TTS"]
    E --> F["s05 Render Assets<br/>36px X-Ray PNGs<br/>Valley-aligned subs"]
    F --> G["s06 Split-Master<br/>Integer frames + PCM<br/>Single AAC mux"]
    G --> H["Outputs<br/>1080p30 MP4 + review.html<br/>qa_sync_audit.py"]
```

---

## Try It Offline in 30 Seconds (Zero API Keys, Zero Media Files)

```bash
git clone https://github.com/rzr002/watchalong-cut.git
cd watchalong-cut
uv sync

# 1. Generate a synthetic 24s 5.1 MKV and run all 6 stages offline -> MP4 + review.html
uv run python run_episode.py --demo

# 2. Audit sync, loudness, and exact frame count on the rendered demo
uv run python scripts/qa_sync_audit.py outputs/synthetic_demo_final.mp4 \
  --plan work/synthetic_demo/edit_plan.json \
  --segs-dir work/synthetic_demo/segs

# 3. Run the 20-test automated suite (covers ingest, grounding, overlays, Split-Master sync & hot re-render)
uv run pytest -q
```

### Run on Your Own Local Media

1. Copy `.env.example` to `.env` and add `GEMINI_API_KEY` if you want automated Gemini beat planning (or pass `--mock-ai` to plan deterministically).
2. Configure `episode_spec.yaml` for your episode (persona, target original-acting ratio, compliance rules, ASR replacement lexicon).
3. Test an 8-minute vertical slice first:
   ```bash
   uv run python run_episode.py --spec episode_spec.yaml --slice-end 00:08:00
   ```
4. Inspect `work/<episode_id>/review.html`, edit any line or cut in `work/<episode_id>/edit_plan.json`, and hot-rebuild just that segment:
   ```bash
   uv run python run_episode.py --spec episode_spec.yaml --rerender-seg seg_0004
   ```
5. Optional local Apple Silicon voiceover (replaces robotic `edge-tts` at $0 API cost):
   ```bash
   uv venv .venv-tts --python 3.13
   uv pip install --python .venv-tts/bin/python mlx-audio soundfile
   .venv-tts/bin/python scripts/qwen3_tts_batch.py work/<ep>/tts_jobs.json work/<ep>/tts dylan
   ```

---

## Install as an AI Agent Skill

Install `skills/watchalong-cut` so your coding or media agent automatically applies the Split-Master sync architecture, zero-spoiler narration rules, mobile overlay sizing, and compliance gates:

- **Claude Code**:
  ```bash
  claude plugin marketplace add rzr002/watchalong-cut
  claude plugin install watchalong-cut@watchalong-cut
  ```
- **Codex**:
  ```bash
  codex plugin marketplace add rzr002/watchalong-cut
  codex plugin add watchalong-cut@watchalong-cut
  ```
- **Antigravity / OpenClaw / `skills.sh`**:
  ```bash
  npx skills add rzr002/watchalong-cut
  ```
- **Local Installer Script**:
  ```bash
  git clone https://github.com/rzr002/watchalong-cut.git
  cd watchalong-cut
  bash scripts/install_skill.sh
  ```

---

## Honest Scope: What Works, and Where Human Taste Still Wins

We archived our own Bilibili channel experiment after three full-episode builds (`v1` → `v2` → `v3`) and distilled the pipeline into this open-source skill. Before you adopt it, here is the honest boundary we observed:

- **Where `watchalong-cut` saves 80% of the grind**: 5.1 center-channel dialogue isolation, shot indexing, primary-source prop verification, exact `0.000s` Split-Master rendering, compliance redaction, mobile-sized card rendering, and rapid single-segment re-renders.
- **Where a human editor still beats full automation**: comedic beat timing, emotional silence before a punchline, J/L-cut audio overlaps across scene changes, and the subtle vocal irony a live host brings to a reaction. Even with zero drift and local neural voiceover, a 100% hands-off AI cut still feels slightly mechanical to discerning viewers.

Treat `watchalong-cut` as a **deterministic rough-cut factory and research workbench** that gets you cleanly to 80%, leaving you free to record human voiceover or fine-tune key transitions in your final 20%.

---

## Repository Layout

```text
watchalong-cut/
├── skills/watchalong-cut/
│   ├── SKILL.md                           # Core AI Agent Skill instructions
│   └── references/
│       ├── split-master-sync.md           # Exact frame/sample math & 44.1kHz trap fix
│       ├── narrative-and-pacing.md        # First-time-viewer spoiler gate & pacing rules
│       ├── mobile-visuals-and-voice.md    # 36px mobile cards, scrims, Qwen3-TTS & valley subs
│       └── compliance-and-limits.md       # Safety spans, ASR lexicon & honest AI limits
├── src/                                   # 6-stage modular pipeline (s01..s06 + models + tts)
├── templates/                             # xray_card.html (780x240) & xray_card_v3.html (840x256 mobile)
├── scripts/
│   ├── qwen3_tts_batch.py                 # Apple Silicon MLX Qwen3-TTS cached batch runner
│   ├── qa_sync_audit.py                   # ffprobe + cross-correlation + montage QA tool
│   └── install_skill.sh                   # Local multi-agent skill symlink installer
├── colab/bandit_chunked_separation.ipynb  # Free Colab T4 BandIt v2 template for 2.0 stereo sources
├── tests/                                 # 20 automated unit & E2E CLI tests
└── run_episode.py                         # Unified CLI (--demo, --slice-end, --rerender-seg)
```

---

## Disclaimer & License

> **Notice:** `watchalong-cut` contains zero copyrighted video, audio, subtitles, or episode transcripts. Users are solely responsible for ensuring they hold appropriate rights or fair-use standing for any local media they process.

Licensed under the **MIT License** — see [LICENSE](LICENSE).
