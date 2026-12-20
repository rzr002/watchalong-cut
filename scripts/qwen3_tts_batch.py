"""Reusable batch runner for human-like local Chinese narration via MLX Qwen3-TTS (1.7B CustomVoice).

Run via `.venv-tts/bin/python scripts/qwen3_tts_batch.py <jobs_json> <out_dir> [speaker]`
Loads the model once into Apple Silicon unified memory, caches every segment WAV by SHA-256 of
(text, speaker, instruct, model_id), applies gentle broadcast voice mastering, and saves manifest JSON.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import soundfile as sf

MODEL_ID = "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit"
SPEAKER = "dylan"
INSTRUCT = (
    "像一个懂行的北京年轻损友坐在沙发上跟朋友聊美剧，声音温暖有质感、自然松弛，"
    "带点冷幽默和生活吐槽感，语速适中略快、有自然呼吸和停顿，"
    "绝不要播音腔、朗诵腔、过度亢奋或机械AI感。"
)


def _job_hash(text: str, speaker: str, instruct: str, model_id: str) -> str:
    return hashlib.sha256(
        json.dumps({"t": text, "s": speaker, "i": instruct, "m": model_id}, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def _master_voice(raw_wav: Path, out_wav: Path) -> float:
    """Apply subtle warm podcast mastering: 75Hz rumble cut + gentle presence + -15 LUFS norm (48kHz stereo)."""
    cmd = [
        "ffmpeg", "-y",
        "-i", str(raw_wav),
        "-af", "highpass=f=75,acompressor=threshold=-20dB:ratio=2.5:attack=15:release=180,loudnorm=I=-15:TP=-1.5:LRA=9",
        "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    info = sf.info(str(out_wav))
    return round(float(info.duration), 3)


def main() -> None:
    jobs_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    speaker = sys.argv[3] if len(sys.argv) > 3 else SPEAKER
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[dict] = json.loads(jobs_path.read_text(encoding="utf-8"))

    manifest_path = out_dir / "manifest.json"
    manifest: dict[str, dict] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    pending: list[tuple[dict, str, Path]] = []
    for j in jobs:
        sid = j["seg_id"]
        txt = j["text"].strip()
        h = _job_hash(txt, speaker, INSTRUCT, MODEL_ID)
        wav_p = out_dir / f"{sid}.wav"
        prev = manifest.get(sid)
        if prev and prev.get("hash") == h and wav_p.exists() and wav_p.stat().st_size > 2000:
            continue
        pending.append((j, h, wav_p))

    print(f"Total jobs: {len(jobs)}, cached: {len(jobs) - len(pending)}, pending: {len(pending)}")
    if not pending:
        return

    from mlx_audio.tts.utils import load_model

    t0 = time.time()
    print(f"Loading {MODEL_ID} (speaker={speaker})...")
    model = load_model(MODEL_ID)
    print(f"Model loaded in {time.time() - t0:.1f}s")

    for idx, (j, h, wav_p) in enumerate(pending, start=1):
        sid = j["seg_id"]
        txt = j["text"].strip()
        t1 = time.time()
        raw_p = out_dir / f".raw_{sid}.wav"
        res = list(
            model.generate_custom_voice(
                text=txt,
                speaker=speaker,
                language="Chinese",
                instruct=INSTRUCT,
            )
        )
        # Concatenate returned audio chunks cleanly if model splits long text internally
        chunks = [np.array(r.audio, dtype=np.float32).squeeze() for r in res]
        sr = int(getattr(res[0], "sample_rate", 24000))
        if len(chunks) > 1:
            pad = np.zeros(int(sr * 0.12), dtype=np.float32)
            joined = []
            for ci, ch in enumerate(chunks):
                if ci > 0:
                    joined.append(pad)
                joined.append(ch)
            arr = np.concatenate(joined)
        else:
            arr = chunks[0]
        sf.write(str(raw_p), arr, sr)
        dur = _master_voice(raw_p, wav_p)
        raw_p.unlink(missing_ok=True)
        elapsed = time.time() - t1
        manifest[sid] = {"hash": h, "duration": dur, "wav_path": str(wav_p), "speaker": speaker}
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [{idx:02d}/{len(pending):02d}] {sid:24s} dur={dur:5.2f}s gen={elapsed:5.1f}s ({dur / max(0.1, elapsed):.2f}x rt) chars={len(txt)}", flush=True)


if __name__ == "__main__":
    main()
