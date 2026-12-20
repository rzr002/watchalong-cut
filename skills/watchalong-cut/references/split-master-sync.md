# Split-Master Zero-Drift A/V Engineering Reference

This document captures the exact root causes of multi-segment FFmpeg A/V drift diagnosed during
full 35–41 minute watch-along renders and the Split-Master architecture that eliminated them.

---

## 1. Root Causes of Drift in Naive Segment Concat

When a 35–40 minute video is assembled from 200–330 short segments (<=8s alternating-crop shots,
VO bridges, and freeze-frame teardowns), three subtle bugs compound:

1. **Per-Segment AAC Frame Granularity (`-505ms` measured across 331 segments)**:
   - Each 30fps video segment truncates to an integer multiple of `1/30s` (`33.333ms`).
   - Each AAC-encoded audio segment encodes in 1024-sample frames (`21.333ms` at 48 kHz) plus a
     priming frame.
   - Concatenating AAC MP4s with `-f concat -c copy` accumulates every 10–50ms mismatch linearly
     until lip sync is half a second off by the finale, with `start_time(v-a) = +0.021333s` and
     non-exact `avg_frame_rate` (~`29.982 fps`).
2. **44.1 kHz Source Sample-Rate Trap (`-290ms` lag / `+8.8%` audio speedup)**:
   - Pitch-shifting with `asetrate=48000*1.02042,atempo=0.97999` assumes the input is already
     `48000 Hz`.
   - Many downloaded MP4s ship `44100 Hz` AAC audio. Feeding `44100 Hz` directly into
     `asetrate=48000*...` silently speeds playback by `48000/44100 = +8.84%` before `atempo`
     corrects only the pitch factor.
   - **Fix**: Always insert `aresample=48000` *before* `asetrate=48000*<pitch_factor>`.
3. **Input-Seeking Offset on Compressed MP4 Audio (`+129ms` offset)**:
   - Seeking directly into an H.264/AAC MP4 with `-ss 700` can land video at `700.000s` and audio
     at `700.129s` depending on packet boundaries.
   - **Fix**: Decode the source audio track once during `s01_ingest` into a linear PCM
     `dialogue_clean.wav` (48 kHz) and always cut original show audio from the PCM WAV, never from
     the compressed MP4 container.

---

## 2. The Split-Master Zero-Drift Architecture (`src/s06_assemble_ffmpeg.py`)

For every segment `seg`:

1. **Snap duration to exact integer 30fps frames**:
   ```python
   n_frames = max(1, int(round(seg.duration * 30)))
   exact_dur = n_frames / 30.0
   exact_samples = n_frames * 1600  # 48000 Hz / 30 fps = exact 1600 samples per frame!
   ```
   Because `48000 / 30 = 1600` is an exact integer, every single video frame maps to an exact
   integer number of audio samples with zero rounding residue.

2. **Dual-output per segment in a single FFmpeg pass**:
   - **Video-only MP4** (`segs/<id>.mp4`):
     - `tpad=stop_mode=clone` safety pad before `fps=30,trim=end_frame=<n_frames>`
     - `-frames:v <n_frames> -r 30 -video_track_timescale 90000 -an`
     - Apple Silicon hardware encode `h264_videotoolbox` (auto-fallback to `libx264`).
   - **Lossless PCM WAV** (`segs/<id>.wav`):
     - `aresample=48000` -> optional `asetrate=48000*<pitch>,atempo=<1/pitch>` -> `apad,atrim=end_sample=<exact_samples>`
     - `-c:a pcm_s16le -ar 48000 -ac 2`

3. **Split-Master Join & Single AAC Mux (`concat_split_master`)**:
   - Join all `segs/*.mp4` losslessly with `ffmpeg -f concat -safe 0 -i list.txt -c:v copy -an`.
   - Join all `segs/*.wav` byte-for-byte with Python's built-in `wave` module.
   - Mux once with a single final AAC encode:
     `ffmpeg -i master_v.mp4 -i master_a.wav -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 192k -ar 48000 -ac 2 -movflags +faststart out.mp4`.

4. **Measured Production Results (36m44s, 253 Segments)**:
   - `avg_frame_rate = 30/1` (`66,131` frames matching plan frame sum exactly)
   - `start_time(v - a) = +0.000000s`
   - `duration(v - a) = +0.000000s`
   - Worst single-segment `v - a` discrepancy across 253 segments: `+0.000000s`
   - Cross-correlation drift against segment WAVs: `+0.00ms` (minute 2), `+0.00ms` (minute 18),
     `+0.38ms` (minute 34).

---

## 3. Dialogue Isolation Strategy (5.1 vs 2.0)

- **5.1 Surround (`channels >= 6`)**: Extract the `FC` (Front Center) channel locally via
  `pan=mono|c0=FC` -> resample to 48 kHz stereo PCM. Strips ~80–90% of licensed stereo score
  locally in seconds with zero GPU cost.
- **2.0 Stereo (`channels == 2`)**:
  - Fast local fallback: mid-channel speech bandpass (`highpass=120,lowpass=7500`) to keep local
    builds unblocked.
  - High-fidelity cloud option: upload audio to Google Colab free T4 and run
    `colab/bandit_chunked_separation.ipynb` (5-minute chunked BandIt v2 vocal/dialogue stem
    separation with OOM-safe stitching).

---

## 4. Automated Sync Verification Gate

Always run `scripts/qa_sync_audit.py` on any release render before delivering:
- Fails (`exit 1`) if `abs(v_dur - a_dur) > 0.04`, `abs(v_start - a_start) > 0.01`, or
  `avg_frame_rate != "30/1"`.
- Reports cross-correlation drift at early/mid/late timestamps, `volumedetect` mean/peak loudness,
  and writes a 12-tile visual QA montage.
