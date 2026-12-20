from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from src.models import (
    AudioMode,
    BeatInfo,
    EditPlan,
    EditSegment,
    EditorialMode,
    EpisodeSpecFile,
    OverlayAssetSpec,
    RiskLevel,
    ShotInfo,
    VerifiedEvent,
    sanitize_asr_text,
)
from src.s03_lore_ground import GeminiRateLimitedClient
from src.tts_engine import TTSSubtitleBoundary, synthesize_speech


class BeatScoreItem(BaseModel):
    beat_id: str
    drama_score: float = Field(ge=1.0, le=10.0)
    visual_hook_score: float = Field(ge=1.0, le=10.0)
    content_flag: str = "none"
    proposed_mode: EditorialMode = EditorialMode.PLAY_VERBATIM
    narration_text: str = ""


class BeatScoreBatch(BaseModel):
    scores: list[BeatScoreItem] = Field(default_factory=list)


def score_beats(
    spec: EpisodeSpecFile,
    beats: list[BeatInfo],
    verified_events: list[VerifiedEvent],
    work_dir: Path,
    use_mock: bool = False,
    client: Optional[GeminiRateLimitedClient] = None,
) -> list[BeatInfo]:
    """Score all beats via Gemini Flash (batched + checkpointed) or deterministic offline heuristics."""
    has_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    mock_mode = use_mock or (not has_key and client is None)
    event_by_beat = {ev.beat_id: ev for ev in verified_events if ev.beat_id}

    cp_path = work_dir / "checkpoint_beat_scores.json"
    cp = json.loads(cp_path.read_text(encoding="utf-8")) if cp_path.exists() else {}

    if mock_mode:
        for i, b in enumerate(beats):
            if b.drama_score == 5.0 and b.visual_hook_score == 5.0:
                b.drama_score = 8.0 if b.has_dialogue else 3.5
                b.visual_hook_score = 7.5 if i == 0 else (6.0 if b.has_dialogue else 4.0)
            if not b.narration_text:
                ev = event_by_beat.get(b.beat_id)
                if ev:
                    b.narration_text = f"停一下兄弟们，这里埋了个硬核现实细节：{ev.card_title}，{ev.card_body[:40]}。"
                elif not b.has_dialogue:
                    b.narration_text = "画面看着冰天雪地岁月静好，实际上主角已经把局彻底搅浑了。"
        return beats

    gem = client or GeminiRateLimitedClient()
    batch_size = 6
    score_map: dict[str, BeatScoreItem] = {}
    for b_idx in range(0, len(beats), batch_size):
        batch_key = f"score_batch_{b_idx // batch_size:03d}"
        if batch_key not in cp:
            batch = beats[b_idx : b_idx + batch_size]
            payload = [
                {
                    "beat_id": b.beat_id,
                    "duration_sec": b.duration_sec,
                    "has_dialogue": b.has_dialogue,
                    "dialogue": b.dialogue_text[:350],
                    "lore": event_by_beat[b.beat_id].card_title if b.beat_id in event_by_beat else None,
                }
                for b in batch
            ]
            prompt = (
                f"You are directing a '{spec.series.persona}' watch-along cut of {spec.episode.episode_title}. "
                "Score each beat (drama_score 1-10, visual_hook_score 1-10), flag 'graphic_violence' if bloody/violent, "
                "and write punchy Chinese '懂行的损友' narration_text ONLY for VO_OVER_FOOTAGE or PAUSE_TEARDOWN beats "
                "(leave empty for PLAY_VERBATIM).\n"
                f"BEATS: {json.dumps(payload, ensure_ascii=False)}"
            )
            raw = gem.call_with_backoff(prompt, schema=BeatScoreBatch)
            parsed = BeatScoreBatch.model_validate(raw)
            cp[batch_key] = [s.model_dump() for s in parsed.scores]
            cp_path.write_text(json.dumps(cp, ensure_ascii=False, indent=2), encoding="utf-8")
        for item in cp[batch_key]:
            s_obj = BeatScoreItem.model_validate(item)
            score_map[s_obj.beat_id] = s_obj

    for b in beats:
        if b.beat_id in score_map:
            sc = score_map[b.beat_id]
            b.drama_score = sc.drama_score
            b.visual_hook_score = sc.visual_hook_score
            b.content_flag = sc.content_flag
            b.proposed_mode = sc.proposed_mode
            if sc.narration_text:
                b.narration_text = sc.narration_text
    return beats


def _split_segment_for_fingerprint(
    seg: EditSegment,
    shots: list[ShotInfo],
    max_clip_sec: float,
    base_crop: int,
    alt_crop: int,
    start_idx: int,
) -> list[EditSegment]:
    """Split continuous PLAY_VERBATIM segments > max_clip_sec without dropping dialogue continuity."""
    total_src = seg.src_out - seg.src_in
    if total_src <= max_clip_sec + 0.05:
        seg.crop_pct = base_crop if start_idx % 2 == 0 else alt_crop
        return [seg]

    # Prefer interior shot boundaries if they keep every piece <= max_clip_sec
    cut_points = [seg.src_in]
    cur = seg.src_in
    interior_shots = sorted(
        sh.start_sec for sh in shots if seg.src_in + 1.5 < sh.start_sec < seg.src_out - 1.5
    )
    while seg.src_out - cur > max_clip_sec:
        valid_shots = [t for t in interior_shots if cur + 2.0 <= t <= cur + max_clip_sec]
        nxt = valid_shots[-1] if valid_shots else round(cur + max_clip_sec, 3)
        cut_points.append(nxt)
        cur = nxt
    cut_points.append(seg.src_out)

    pieces: list[EditSegment] = []
    for k in range(len(cut_points) - 1):
        s_in = round(cut_points[k], 3)
        s_out = round(cut_points[k + 1], 3)
        dur = round((s_out - s_in) / seg.speed, 3)
        if dur <= 0.1:
            continue
        piece_overlays = []
        if k == 0:
            for ov in seg.overlays:
                clamped = ov.model_copy(update={"end_sec": min(ov.end_sec, max(ov.start_sec + 0.5, dur - 0.1))})
                piece_overlays.append(clamped)
        pieces.append(
            EditSegment(
                seg_id=f"{seg.seg_id}_p{k + 1}",
                beat_id=seg.beat_id,
                mode=seg.mode,
                src_in=s_in,
                src_out=s_out,
                duration=dur,
                speed=seg.speed,
                risk_level=seg.risk_level,
                secondary_risk=seg.secondary_risk,
                audio_mode=seg.audio_mode,
                crop_pct=base_crop if (start_idx + k) % 2 == 0 else alt_crop,
                narration_text="" if k > 0 else seg.narration_text,
                asr_clean=seg.asr_clean,
                overlays=piece_overlays,
                notes=seg.notes,
            )
        )
    return pieces


def _resolve_risk_and_audio(beat: BeatInfo, spec: EpisodeSpecFile) -> tuple[RiskLevel, Optional[RiskLevel], AudioMode]:
    risk = beat.risk_level
    sec_risk = beat.secondary_risk
    audio_mode = AudioMode.FC_DIALOGUE_PITCHED

    if beat.content_flag == "graphic_violence" and risk == RiskLevel.SAFE:
        risk = RiskLevel.BLOOD_DESAT
        audio_mode = AudioMode.FC_DIALOGUE_DUCKED
    elif beat.content_flag == "heavy_score_montage":
        audio_mode = AudioMode.MUTE_LICENSED_MUSIC

    # Match explicit spec overrides if beat anchor_tag or dialogue mentions beat key
    for ov in spec.episode.mandatory_risk_overrides:
        if beat.anchor_tag == ov.beat or ov.beat in beat.dialogue_text.lower():
            risk = ov.risk_level
            sec_risk = ov.secondary_risk
            if ov.audio_mode:
                audio_mode = ov.audio_mode
    return risk, sec_risk, audio_mode


def solve_editorial_budget(
    spec: EpisodeSpecFile,
    shots: list[ShotInfo],
    beats: list[BeatInfo],
    verified_events: list[VerifiedEvent],
    target_duration_sec: Optional[float] = None,
) -> EditPlan:
    """Deterministic budget solver keeping 50-70% original acting + 30-50% VO/teardowns."""
    total_raw_sec = sum(b.duration_sec for b in beats)
    if target_duration_sec is None:
        if total_raw_sec >= 2400.0:
            # Full ~68m episode -> center of [38, 45] min
            target_duration_sec = 41.0 * 60.0
        else:
            # Short slice -> proportionally keep ~68% runtime
            target_duration_sec = max(12.0, round(total_raw_sec * 0.68, 2))

    target_orig_sec = target_duration_sec * 0.60
    max_orig_sec = target_duration_sec * spec.global_targets.original_acting_ratio[1]
    min_orig_sec = target_duration_sec * spec.global_targets.original_acting_ratio[0]

    event_by_beat: dict[str, list[VerifiedEvent]] = {}
    for ev in verified_events:
        if ev.beat_id:
            event_by_beat.setdefault(ev.beat_id, []).append(ev)

    # 1. Rank dialogue-bearing beats to fill PLAY_VERBATIM (~60% budget)
    ranked_acting = sorted(
        [b for b in beats if b.has_dialogue],
        key=lambda b: (b.drama_score + 0.3 * b.visual_hook_score),
        reverse=True,
    )
    selected_pv: set[str] = set()
    orig_acc = 0.0
    for b in ranked_acting:
        if orig_acc + b.duration_sec <= max_orig_sec or orig_acc < min_orig_sec:
            selected_pv.add(b.beat_id)
            orig_acc += b.duration_sec
        if orig_acc >= target_orig_sec:
            break

    # 2. Ensure scene continuity: every scene keeps at least 1 PV or VO_OVER_FOOTAGE beat
    scene_groups: dict[str, list[BeatInfo]] = {}
    for b in beats:
        scene_groups.setdefault(b.scene_id, []).append(b)

    selected_vo: set[str] = set()
    for sc_id, sc_beats in scene_groups.items():
        if any(b.beat_id in selected_pv for b in sc_beats):
            continue
        best = max(sc_beats, key=lambda b: b.drama_score + b.visual_hook_score)
        selected_vo.add(best.beat_id)

    # Also add remaining highest-value beats up to remaining budget (~25% VO_OVER_FOOTAGE)
    remaining_vo_budget = max(0.0, (target_duration_sec - orig_acc) * 0.50)
    vo_acc = 0.0
    speed_default = round(sum(spec.global_targets.compress_speed_range) / 2.0, 2)
    remaining_candidates = sorted(
        [b for b in beats if b.beat_id not in selected_pv and b.beat_id not in selected_vo],
        key=lambda b: (b.drama_score + 0.3 * b.visual_hook_score),
        reverse=True,
    )
    for b in remaining_candidates:
        est_vo_dur = b.duration_sec / speed_default
        if vo_acc + est_vo_dur <= remaining_vo_budget:
            selected_vo.add(b.beat_id)
            vo_acc += est_vo_dur

    # 3. Assemble chronological segments with compliance checks + teardowns
    raw_segments: list[EditSegment] = []
    seg_counter = 1
    fps = float(spec.fingerprint_defense.output_fps)
    pre_cut_sec = spec.compliance_policy.pre_impact_cut_frames / fps

    for b in beats:
        risk, sec_risk, audio_mode = _resolve_risk_and_audio(b, spec)
        beat_events = event_by_beat.get(b.beat_id, [])

        if b.beat_id in selected_pv:
            src_out = b.end_sec
            if risk == RiskLevel.IMPACT_CUTOFF_2F and (src_out - b.start_sec) > pre_cut_sec + 0.5:
                src_out = round(src_out - pre_cut_sec, 3)
            overlays = [
                OverlayAssetSpec(
                    asset_id=f"card_{ev.fact_id}",
                    png_path="",
                    start_sec=0.5,
                    end_sec=min(6.5, max(2.0, src_out - b.start_sec - 0.3)),
                    x=48,
                    y=48,
                    kind="xray_card",
                )
                for ev in beat_events[:1]
            ]
            seg = EditSegment(
                seg_id=f"seg_{seg_counter:04d}",
                beat_id=b.beat_id,
                mode=EditorialMode.PLAY_VERBATIM,
                src_in=b.start_sec,
                src_out=src_out,
                duration=round(src_out - b.start_sec, 3),
                speed=1.0,
                risk_level=risk,
                secondary_risk=sec_risk,
                audio_mode=audio_mode,
                narration_text="",
                overlays=overlays,
                notes=f"原片演技保留 ({b.beat_id})",
            )
            seg_counter += 1
            split_segs = _split_segment_for_fingerprint(
                seg,
                shots=shots,
                max_clip_sec=spec.fingerprint_defense.max_uncut_clip_sec,
                base_crop=spec.fingerprint_defense.base_scale_crop_pct,
                alt_crop=spec.fingerprint_defense.alt_punch_crop_pct,
                start_idx=len(raw_segments),
            )
            raw_segments.extend(split_segs)

            # Insert PAUSE_TEARDOWN right after anchor beat if it carries grounded trivia
            for ev in beat_events[:1]:
                raw_text = f"暂停补个细节：{ev.card_title}。{ev.card_body}"
                clean_vo, _ = sanitize_asr_text(raw_text, spec.compliance_policy.asr_banned_lexicon)
                raw_segments.append(
                    EditSegment(
                        seg_id=f"seg_{seg_counter:04d}",
                        beat_id=b.beat_id,
                        mode=EditorialMode.PAUSE_TEARDOWN,
                        src_in=src_out,
                        src_out=src_out,
                        duration=6.0,
                        speed=1.0,
                        risk_level=RiskLevel.SAFE,
                        audio_mode=AudioMode.VO_ONLY_AMBIENT_BED,
                        crop_pct=spec.fingerprint_defense.base_scale_crop_pct,
                        narration_text=clean_vo,
                        asr_clean=True,
                        visual_insert_path=ev.insert_image_path,
                        overlays=[
                            OverlayAssetSpec(
                                asset_id=f"pause_card_{ev.fact_id}",
                                png_path="",
                                start_sec=0.2,
                                end_sec=5.6,
                                x=48,
                                y=48,
                                kind="xray_card",
                            )
                        ],
                        notes=f"X-Ray 现实拆解: {ev.card_title}",
                    )
                )
                seg_counter += 1

        elif b.beat_id in selected_vo:
            spd = 1.0 if b.has_dialogue else speed_default
            dur = round(max(1.0, (b.end_sec - b.start_sec) / spd), 3)
            raw_text = b.narration_text or "看这段画面看着平淡，其实暗线已经在悄悄往前推了。"
            clean_vo, _ = sanitize_asr_text(raw_text, spec.compliance_policy.asr_banned_lexicon)
            raw_segments.append(
                EditSegment(
                    seg_id=f"seg_{seg_counter:04d}",
                    beat_id=b.beat_id,
                    mode=EditorialMode.VO_OVER_FOOTAGE,
                    src_in=b.start_sec,
                    src_out=b.end_sec,
                    duration=dur,
                    speed=spd,
                    risk_level=risk,
                    secondary_risk=sec_risk,
                    audio_mode=AudioMode.VO_ONLY_AMBIENT_BED,
                    crop_pct=spec.fingerprint_defense.base_scale_crop_pct,
                    narration_text=clean_vo,
                    asr_clean=True,
                    notes=f"倍速过场+损友旁白 ({b.beat_id})",
                )
            )
            seg_counter += 1

    # Recompute budget totals
    pv_sec = sum(s.duration for s in raw_segments if s.mode == EditorialMode.PLAY_VERBATIM)
    vo_sec = sum(s.duration for s in raw_segments if s.mode in (EditorialMode.VO_OVER_FOOTAGE, EditorialMode.PAUSE_TEARDOWN))
    tot_sec = max(0.001, pv_sec + vo_sec)

    return EditPlan(
        episode_id=spec.episode.id,
        target_duration_sec=round(target_duration_sec, 2),
        actual_duration_sec=round(tot_sec, 2),
        original_acting_sec=round(pv_sec, 2),
        vo_teardown_sec=round(vo_sec, 2),
        original_ratio=round(pv_sec / tot_sec, 3),
        segments=raw_segments,
    )


def apply_tts_timecode_lock(
    segments: list[EditSegment],
    measured_tts_durations: dict[str, float],
) -> list[EditSegment]:
    """Lock segment durations to exact synthesized TTS durations via freeze_tail_sec so VO never bleeds."""
    for seg in segments:
        tts_dur = measured_tts_durations.get(seg.seg_id)
        if tts_dur is None or tts_dur <= 0.0:
            continue
        seg.tts_duration_sec = round(tts_dur, 3)
        if seg.mode == EditorialMode.PAUSE_TEARDOWN:
            seg.duration = round(max(2.0, tts_dur + 0.5), 3)
            seg.freeze_tail_sec = seg.duration
            for ov in seg.overlays:
                if ov.kind == "xray_card":
                    ov.end_sec = round(max(ov.start_sec + 1.0, seg.duration - 0.3), 3)
        elif seg.mode == EditorialMode.VO_OVER_FOOTAGE:
            visual_dur = round((seg.src_out - seg.src_in) / seg.speed, 3)
            if tts_dur + 0.2 > visual_dur:
                tail = round((tts_dur + 0.3) - visual_dur, 3)
                seg.freeze_tail_sec = tail
                seg.duration = round(visual_dur + tail, 3)
            else:
                seg.freeze_tail_sec = 0.0
                seg.duration = visual_dur
    return segments


def run_plan_and_tts(
    spec: EpisodeSpecFile,
    shots: list[ShotInfo],
    beats: list[BeatInfo],
    verified_events: list[VerifiedEvent],
    work_dir: Path | str,
    use_mock: bool = False,
    tts_engine: Optional[str] = None,
    target_duration_sec: Optional[float] = None,
    client: Optional[GeminiRateLimitedClient] = None,
) -> EditPlan:
    """Execute Stage 4 beat scoring, budget solving, TTS generation, and timecode lock."""
    w_dir = Path(work_dir)
    tts_dir = w_dir / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)

    scored_beats = score_beats(spec, beats, verified_events, work_dir=w_dir, use_mock=use_mock, client=client)
    plan = solve_editorial_budget(spec, shots, scored_beats, verified_events, target_duration_sec=target_duration_sec)

    engine = tts_engine or spec.tts.engine
    measured_durs: dict[str, float] = {}
    boundaries_by_seg: dict[str, list[dict]] = {}

    for seg in plan.segments:
        if not seg.narration_text.strip():
            continue
        clean_text, _ = sanitize_asr_text(seg.narration_text, spec.compliance_policy.asr_banned_lexicon)
        seg.narration_text = clean_text
        seg.asr_clean = True

        audio_path, dur_sec, bounds = synthesize_speech(
            clean_text,
            out_path=tts_dir / f"{seg.seg_id}",
            engine=engine,
            voice=spec.tts.voice,
            rate=spec.tts.rate,
        )
        seg.tts_audio_path = str(audio_path)
        measured_durs[seg.seg_id] = dur_sec
        boundaries_by_seg[seg.seg_id] = [b.model_dump() for b in bounds]

    apply_tts_timecode_lock(plan.segments, measured_durs)

    pv_sec = sum(s.duration for s in plan.segments if s.mode == EditorialMode.PLAY_VERBATIM)
    vo_sec = sum(s.duration for s in plan.segments if s.mode in (EditorialMode.VO_OVER_FOOTAGE, EditorialMode.PAUSE_TEARDOWN))
    tot_sec = max(0.001, pv_sec + vo_sec)
    plan.actual_duration_sec = round(tot_sec, 2)
    plan.original_acting_sec = round(pv_sec, 2)
    plan.vo_teardown_sec = round(vo_sec, 2)
    plan.original_ratio = round(pv_sec / tot_sec, 3)

    (w_dir / "tts_boundaries.json").write_text(
        json.dumps(boundaries_by_seg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (w_dir / "edit_plan.json").write_text(
        plan.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return plan
