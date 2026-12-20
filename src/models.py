from __future__ import annotations

from enum import Enum
from pathlib import Path
import re
from typing import Optional

import yaml
from pydantic import BaseModel, Field, model_validator


class EditorialMode(str, Enum):
    PLAY_VERBATIM = "PLAY_VERBATIM"
    VO_OVER_FOOTAGE = "VO_OVER_FOOTAGE"
    PAUSE_TEARDOWN = "PAUSE_TEARDOWN"
    DROP = "DROP"


class RiskLevel(str, Enum):
    SAFE = "safe"
    BLOOD_DESAT = "blood_desat"
    IMPACT_CUTOFF_2F = "impact_cutoff_2f"
    NUDITY_BLUR = "nudity_blur"
    SELF_HARM_SKIP = "self_harm_skip"
    CORPSE_COOL = "corpse_cool"


class AudioMode(str, Enum):
    FC_DIALOGUE_PITCHED = "fc_dialogue_pitched"
    FC_DIALOGUE_DUCKED = "fc_dialogue_ducked"
    VO_ONLY_AMBIENT_BED = "vo_only_ambient_bed"
    MUTE_LICENSED_MUSIC = "mute_licensed_music"


class SeriesConfig(BaseModel):
    id: str
    title_zh: str
    title_en: str
    persona: str


class GlobalTargetsConfig(BaseModel):
    duration_min_range: tuple[float, float] = (38.0, 45.0)
    original_acting_ratio: tuple[float, float] = (0.50, 0.70)
    vo_teardown_ratio: tuple[float, float] = (0.30, 0.50)
    compress_speed_range: tuple[float, float] = (1.25, 1.80)
    min_beat_gap_sec: float = 0.60
    max_pause_silence_sec: float = 2.50


class FingerprintDefenseConfig(BaseModel):
    output_width: int = 1920
    output_height: int = 1080
    output_fps: int = 30
    base_scale_crop_pct: int = 105
    alt_punch_crop_pct: int = 112
    crop_anchor_y: float = 0.5
    max_uncut_clip_sec: float = 8.0
    pitch_shift_semitones: float = 0.35
    ambient_bed_db: float = -28.0
    horizontal_mirror: bool = False


class CompliancePolicyConfig(BaseModel):
    pre_impact_cut_frames: int = 2
    blood_red_desat_pct: int = -90
    corpse_desat_pct: int = -40
    sfx_gore_duck_db: float = -15.0
    asr_banned_lexicon: dict[str, str] = Field(default_factory=dict)


class TTSConfig(BaseModel):
    engine: str = "edge"
    voice: str = "zh-CN-YunxiNeural"
    rate: str = "+8%"
    target_lufs: float = -14.0


class RiskOverride(BaseModel):
    beat: str
    risk_level: RiskLevel
    secondary_risk: Optional[RiskLevel] = None
    audio_mode: Optional[AudioMode] = None


class ScorecardSpec(BaseModel):
    label_a: str
    label_b: str


class XRayTeardownSpec(BaseModel):
    after_anchor: str
    topic: str
    wiki_query: Optional[str] = None
    scorecard: Optional[ScorecardSpec] = None


class LoreSourcesConfig(BaseModel):
    fargo_wiki_url: Optional[str] = None
    imdb_trivia_url: Optional[str] = None
    reddit_json_url: Optional[str] = None
    wikipedia_queries: list[str] = Field(default_factory=list)


class EpisodeConfig(BaseModel):
    id: str
    episode_number: int = 1
    episode_title: str
    input_video: str
    input_subtitle: Optional[str] = None
    publish_title_zh: str
    cover_hook_text: str = ""
    cold_open_sec: float = 15.0
    lore_sources: LoreSourcesConfig = Field(default_factory=LoreSourcesConfig)
    keep_acting_anchors: list[str] = Field(default_factory=list)
    mandatory_risk_overrides: list[RiskOverride] = Field(default_factory=list)
    xray_teardowns: list[XRayTeardownSpec] = Field(default_factory=list)


class EpisodeSpecFile(BaseModel):
    schema_version: str = "1.0"
    series: SeriesConfig
    global_targets: GlobalTargetsConfig = Field(default_factory=GlobalTargetsConfig)
    fingerprint_defense: FingerprintDefenseConfig = Field(default_factory=FingerprintDefenseConfig)
    compliance_policy: CompliancePolicyConfig = Field(default_factory=CompliancePolicyConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    episode: EpisodeConfig


class ProbeResult(BaseModel):
    path: str
    duration_sec: float
    width: int
    height: int
    fps: float
    audio_channels: int
    channel_layout: str
    subtitle_codec: Optional[str] = None


class IngestManifest(BaseModel):
    source_video_path: str
    working_video_path: str
    proxy_mp4_path: str
    audio_strategy: str
    dialogue_wav_path: str
    sfx_wav_path: Optional[str] = None
    stereo_flac_for_colab_path: Optional[str] = None
    subtitles_srt_path: str
    probe: ProbeResult


class ShotInfo(BaseModel):
    shot_id: int
    start_sec: float
    end_sec: float
    duration_sec: float
    keyframe_path: Optional[str] = None


class SubtitleCue(BaseModel):
    index: int
    start_sec: float
    end_sec: float
    text: str


class BeatInfo(BaseModel):
    beat_id: str
    scene_id: str
    start_sec: float
    end_sec: float
    duration_sec: float
    shot_ids: list[int] = Field(default_factory=list)
    dialogue_text: str = ""
    has_dialogue: bool = False
    contact_sheet_path: Optional[str] = None
    drama_score: float = 5.0
    visual_hook_score: float = 5.0
    content_flag: str = "none"
    proposed_mode: EditorialMode = EditorialMode.PLAY_VERBATIM
    risk_level: RiskLevel = RiskLevel.SAFE
    secondary_risk: Optional[RiskLevel] = None
    narration_text: str = ""
    anchor_tag: Optional[str] = None


class LoreFact(BaseModel):
    fact_id: str
    source_url: str
    source_name: str
    title: str
    claim: str
    quote_anchors: list[str] = Field(default_factory=list)
    wiki_query: Optional[str] = None


class VerifiedEvent(BaseModel):
    fact_id: str
    source_url: str
    verified_present: bool
    exact_shot_id: int
    beat_id: Optional[str] = None
    timestamp_sec: float
    evidence: str
    card_badge: str = "现实考据"
    card_title: str
    card_body: str
    scorecard: Optional[ScorecardSpec] = None
    wiki_query: Optional[str] = None
    insert_image_path: Optional[str] = None


class OverlayAssetSpec(BaseModel):
    asset_id: str
    png_path: str
    start_sec: float
    end_sec: float
    x: int = 48
    y: int = 48
    kind: str = "xray_card"  # xray_card | subtitle | zoom_insert


class EditSegment(BaseModel):
    seg_id: str = Field(min_length=1)
    beat_id: Optional[str] = None
    mode: EditorialMode
    src_in: float = Field(ge=0.0)
    src_out: float = Field(ge=0.0)
    duration: float = Field(gt=0.0)
    speed: float = Field(default=1.0, gt=0.0)
    risk_level: RiskLevel = RiskLevel.SAFE
    secondary_risk: Optional[RiskLevel] = None
    audio_mode: AudioMode = AudioMode.FC_DIALOGUE_PITCHED
    crop_pct: int = 105
    narration_text: str = ""
    asr_clean: bool = True
    tts_audio_path: Optional[str] = None
    tts_duration_sec: float = 0.0
    freeze_tail_sec: float = 0.0
    visual_insert_path: Optional[str] = None
    overlays: list[OverlayAssetSpec] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def _validate_bounds(self) -> "EditSegment":
        if self.src_out < self.src_in:
            raise ValueError(f"src_out ({self.src_out}) cannot be less than src_in ({self.src_in})")
        return self


class EditPlan(BaseModel):
    episode_id: str
    target_duration_sec: float
    actual_duration_sec: float = 0.0
    original_acting_sec: float = 0.0
    vo_teardown_sec: float = 0.0
    original_ratio: float = 0.0
    segments: list[EditSegment] = Field(default_factory=list)


def load_episode_spec(path: Path | str) -> EpisodeSpecFile:
    """Load and validate an episode_spec.yaml file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return EpisodeSpecFile.model_validate(raw)


def sanitize_asr_text(text: str, banned_lexicon: dict[str, str]) -> tuple[str, list[tuple[str, str]]]:
    """Replace Bilibili ASR trigger words with safe buddy-slang alternatives."""
    cleaned = text
    applied: list[tuple[str, str]] = []
    for pattern, replacement in banned_lexicon.items():
        if re.search(pattern, cleaned):
            cleaned = re.sub(pattern, replacement, cleaned)
            applied.append((pattern, replacement))
    return cleaned, applied
