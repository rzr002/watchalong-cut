from pathlib import Path
import json

import httpx
import pytest

from src.models import BeatInfo, LoreFact, ShotInfo, VerifiedEvent, load_episode_spec
from src.s03_lore_ground import (
    DailyQuotaExhaustedError,
    GeminiRateLimitedClient,
    filter_verified_events,
    run_lore_grounding,
    scrape_lore_corpus,
)


def test_scrape_lore_corpus_uses_http_and_spec_anchors(tmp_path: Path):
    spec = load_episode_spec(Path(__file__).resolve().parent.parent / "episode_spec.yaml")

    def handler(request: httpx.Request) -> httpx.Response:
        if "en.wikipedia.org/api/rest_v1/page/summary/" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "title": "Richard Crafts",
                    "extract": "1986 Newtown Connecticut woodchipper murder case.",
                    "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Richard_Crafts"}},
                },
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    facts = scrape_lore_corpus(spec, out_dir=tmp_path, http_client=client)
    assert len(facts) >= 6
    assert any("Richard Crafts" in f.title or "Woodchipper" in f.claim for f in facts)
    assert all(f.source_url for f in facts)
    assert (tmp_path / "lore_corpus.json").exists()


def test_rate_limit_retries_rpm_and_halts_on_daily_rpd(tmp_path: Path):
    sleeps: list[float] = []
    attempts = {"count": 0}

    def flaky_rpm_fn(prompt: str, image_path=None, schema=None):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: Rate limit TPM exceeded per minute")
        return {"ok": True}

    wrapper = GeminiRateLimitedClient(
        call_fn=flaky_rpm_fn,
        sleep_fn=lambda s: sleeps.append(s),
        max_retries=4,
    )
    res = wrapper.call_with_backoff("hello")
    assert res == {"ok": True}
    assert attempts["count"] == 3
    assert len(sleeps) == 2

    # Daily RPD error must NOT retry endlessly — must raise DailyQuotaExhaustedError immediately
    def daily_rpd_fn(prompt: str, image_path=None, schema=None):
        raise RuntimeError("429 RESOURCE_EXHAUSTED: RequestsPerDay quota exceeded")

    wrapper_daily = GeminiRateLimitedClient(
        call_fn=daily_rpd_fn,
        sleep_fn=lambda s: sleeps.append(s),
        max_retries=4,
    )
    with pytest.raises(DailyQuotaExhaustedError):
        wrapper_daily.call_with_backoff("hello")


def test_filter_verified_events_rejects_hallucinated_shots_and_missing_urls():
    valid_shots = {1, 2, 3}
    raw_events = [
        VerifiedEvent(
            fact_id="f1",
            source_url="https://en.wikipedia.org/wiki/Richard_Crafts",
            verified_present=True,
            exact_shot_id=2,
            timestamp_sec=12.0,
            evidence="Snowy road and opening title card visible",
            card_title="真实故事？纯属忽悠",
            card_body="原型来自1986碎木机案",
        ),
        VerifiedEvent(
            fact_id="f2",
            source_url="https://example.com/fake",
            verified_present=True,
            exact_shot_id=999,  # Hallucinated shot!
            timestamp_sec=99.0,
            evidence="Not in this episode",
            card_title="Ghost",
            card_body="Should be dropped",
        ),
        VerifiedEvent(
            fact_id="f3",
            source_url="",  # Missing source URL!
            verified_present=True,
            exact_shot_id=1,
            timestamp_sec=3.0,
            evidence="Visible",
            card_title="Unsourced",
            card_body="Should be dropped",
        ),
        VerifiedEvent(
            fact_id="f4",
            source_url="https://example.com/ok",
            verified_present=False,  # Visual check failed
            exact_shot_id=3,
            timestamp_sec=20.0,
            evidence="Not visible",
            card_title="Absent",
            card_body="Should be dropped",
        ),
    ]
    kept = filter_verified_events(raw_events, valid_shot_ids=valid_shots)
    assert [e.fact_id for e in kept] == ["f1"]


def test_run_lore_grounding_checkpoint_resume_and_offline_mode(tmp_path: Path):
    spec = load_episode_spec(Path(__file__).resolve().parent.parent / "episode_spec.yaml")
    grid_img = tmp_path / "grid.jpg"
    from PIL import Image
    Image.new("RGB", (640, 360), (20, 30, 40)).save(grid_img)

    shots = [
        ShotInfo(shot_id=1, start_sec=0.0, end_sec=8.0, duration_sec=8.0),
        ShotInfo(shot_id=2, start_sec=8.0, end_sec=20.0, duration_sec=12.0),
    ]
    beats = [
        BeatInfo(
            beat_id="beat_0001",
            scene_id="scene_001",
            start_sec=0.0,
            end_sec=8.0,
            duration_sec=8.0,
            shot_ids=[1],
            dialogue_text="This is a true story. Bemidji Minnesota.",
            has_dialogue=True,
            contact_sheet_path=str(grid_img),
        ),
        BeatInfo(
            beat_id="beat_0002",
            scene_id="scene_001",
            start_sec=8.0,
            end_sec=20.0,
            duration_sec=12.0,
            shot_ids=[2],
            dialogue_text="Aw geez, Lester, you okay at the emergency room?",
            has_dialogue=True,
            contact_sheet_path=str(grid_img),
        ),
    ]
    verified = run_lore_grounding(
        spec=spec,
        shots=shots,
        beats=beats,
        work_dir=tmp_path,
        use_mock=True,
        offline_scrape=True,
    )
    assert len(verified) >= 1
    assert all(v.exact_shot_id in {1, 2} for v in verified)
    assert (tmp_path / "verified_events.json").exists()
    assert (tmp_path / "checkpoint_pass1.json").exists()
    assert (tmp_path / "checkpoint_pass2.json").exists()
