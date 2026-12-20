from pathlib import Path

import pytest

from src.models import (
    AudioMode,
    BeatInfo,
    EditSegment,
    EditorialMode,
    RiskLevel,
    ShotInfo,
    VerifiedEvent,
    load_episode_spec,
)
from src.s04_plan_and_tts import (
    apply_tts_timecode_lock,
    run_plan_and_tts,
    solve_editorial_budget,
)
from src.tts_engine import group_word_boundaries, synthesize_speech


def _make_sample_beats_and_shots(total_sec: float = 120.0):
    shots = []
    beats = []
    t = 0.0
    sid = 1
    for i in range(1, 9):
        dur = 15.0
        sh_ids = [sid, sid + 1]
        shots.append(ShotInfo(shot_id=sid, start_sec=t, end_sec=t + 7.5, duration_sec=7.5))
        shots.append(ShotInfo(shot_id=sid + 1, start_sec=t + 7.5, end_sec=t + 15.0, duration_sec=7.5))
        sid += 2
        has_diag = i in (2, 3, 5, 6, 8)
        beats.append(
            BeatInfo(
                beat_id=f"beat_{i:04d}",
                scene_id=f"scene_{(i + 1) // 2:03d}",
                start_sec=t,
                end_sec=t + dur,
                duration_sec=dur,
                shot_ids=sh_ids,
                dialogue_text="Lester talks to Malvo in hospital." if has_diag else "",
                has_dialogue=has_diag,
                drama_score=8.5 if has_diag else 3.0,
                visual_hook_score=7.0 if i == 1 else 4.5,
                content_flag="graphic_violence" if i == 6 else "none",
                narration_text="这波他抄起锤子杀妻后还自残，场面太血腥。" if i == 6 else "兄弟你看这里细节拉满。",
            )
        )
        t += dur
    return shots, beats


def test_budget_solver_splits_long_clips_and_sanitizes_asr():
    spec = load_episode_spec(Path(__file__).resolve().parent.parent / "episode_spec.yaml")
    shots, beats = _make_sample_beats_and_shots(120.0)
    events = [
        VerifiedEvent(
            fact_id="curated_01",
            source_url="https://en.wikipedia.org/wiki/Richard_Crafts",
            verified_present=True,
            exact_shot_id=3,
            beat_id="beat_0002",
            timestamp_sec=16.0,
            evidence="Hospital scene",
            card_title="真实故事？纯属忽悠",
            card_body="原型来自1986碎木机案",
        )
    ]

    plan = solve_editorial_budget(spec, shots, beats, events, target_duration_sec=75.0)
    assert len(plan.segments) > 0

    # Every PLAY_VERBATIM segment must be <= max_uncut_clip_sec (8.0s)
    pv_segs = [s for s in plan.segments if s.mode == EditorialMode.PLAY_VERBATIM]
    assert len(pv_segs) > 0
    for seg in pv_segs:
        assert seg.duration <= spec.fingerprint_defense.max_uncut_clip_sec + 0.01

    # Alternating crop_pct breaks frame hashing on consecutive splits of the same beat
    beat2_segs = [s for s in pv_segs if s.beat_id == "beat_0002"]
    if len(beat2_segs) >= 2:
        assert beat2_segs[0].crop_pct != beat2_segs[1].crop_pct

    # Original acting ratio stays in [0.45, 0.75] (tight target 0.50-0.70)
    assert 0.45 <= plan.original_ratio <= 0.75

    # ASR banned words must be sanitized everywhere in narration_text
    for seg in plan.segments:
        assert "杀妻" not in seg.narration_text
        assert "自残" not in seg.narration_text
        assert "血腥" not in seg.narration_text

    # Graphic violence beat gets protective risk level
    beat6_segs = [s for s in plan.segments if s.beat_id == "beat_0006"]
    assert any(s.risk_level in (RiskLevel.BLOOD_DESAT, RiskLevel.IMPACT_CUTOFF_2F) for s in beat6_segs)


def test_tts_timecode_lock_prevents_bleed_via_freeze_tail(tmp_path: Path):
    seg_vo = EditSegment(
        seg_id="seg_vo",
        mode=EditorialMode.VO_OVER_FOOTAGE,
        src_in=0.0,
        src_out=6.0,
        duration=6.0,
        speed=1.0,
        narration_text="测试一段需要九秒的损友旁白解说。",
    )
    seg_next = EditSegment(
        seg_id="seg_next",
        mode=EditorialMode.PLAY_VERBATIM,
        src_in=6.0,
        src_out=12.0,
        duration=6.0,
        speed=1.0,
    )
    # Simulate TTS measured at 9.2s while footage is only 6.0s
    locked = apply_tts_timecode_lock([seg_vo, seg_next], measured_tts_durations={"seg_vo": 9.2})
    assert locked[0].tts_duration_sec == pytest.approx(9.2)
    assert locked[0].freeze_tail_sec >= 3.2
    assert locked[0].duration >= 9.2
    assert locked[1].src_in == 6.0  # Next acting segment src_in remains intact!


def test_group_word_boundaries_avoids_dangling_punctuation_conjunction():
    events = [
        (0.0, 0.8, "这哥们平时"),
        (0.8, 1.6, "老实巴交；"),
        (1.6, 2.0, "而"),
        (2.0, 3.0, "今晚他彻底"),
        (3.0, 3.8, "摊上大事了。"),
    ]
    clauses = group_word_boundaries(events, max_chars=18)
    assert len(clauses) == 2
    assert clauses[0].text == "这哥们平时老实巴交；"
    assert clauses[1].text.startswith("而今晚")


def test_synthesize_stub_and_run_plan_and_tts(tmp_path: Path):
    audio_path, dur, boundaries = synthesize_speech(
        "哥们儿，开头这句纯属真实故事就是科恩兄弟一本正经胡说八道。",
        out_path=tmp_path / "line.wav",
        engine="silent_stub",
    )
    assert audio_path.exists()
    assert dur > 1.0
    assert len(boundaries) >= 1

    spec = load_episode_spec(Path(__file__).resolve().parent.parent / "episode_spec.yaml")
    shots, beats = _make_sample_beats_and_shots(120.0)
    events = [
        VerifiedEvent(
            fact_id="curated_01",
            source_url="https://en.wikipedia.org/wiki/Richard_Crafts",
            verified_present=True,
            exact_shot_id=3,
            beat_id="beat_0002",
            timestamp_sec=16.0,
            evidence="Hospital",
            card_title="真实故事？纯属忽悠",
            card_body="原型来自1986碎木机案",
        )
    ]
    plan = run_plan_and_tts(
        spec=spec,
        shots=shots,
        beats=beats,
        verified_events=events,
        work_dir=tmp_path,
        use_mock=True,
        tts_engine="silent_stub",
        target_duration_sec=75.0,
    )
    assert (tmp_path / "edit_plan.json").exists()
    tts_segs = [s for s in plan.segments if s.narration_text]
    assert len(tts_segs) > 0
    assert all(s.tts_audio_path and Path(s.tts_audio_path).exists() for s in tts_segs)
