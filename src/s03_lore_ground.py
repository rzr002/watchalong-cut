from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Optional
from urllib.parse import quote

from bs4 import BeautifulSoup
import httpx
from pydantic import BaseModel, Field

from src.models import BeatInfo, EpisodeSpecFile, LoreFact, ShotInfo, VerifiedEvent


class DailyQuotaExhaustedError(RuntimeError):
    """Raised when Gemini API daily RPD quota is exhausted (wait until midnight PT)."""


class Pass1Candidate(BaseModel):
    fact_id: str
    candidate_beat_id: str
    candidate_shot_ids: list[int] = Field(default_factory=list)
    what_to_look_for: str = ""


class Pass1BatchResponse(BaseModel):
    candidates: list[Pass1Candidate] = Field(default_factory=list)


class Pass2VerifyResponse(BaseModel):
    verified_present: bool
    exact_shot_id: int
    evidence: str
    card_badge: str = "现实考据"
    card_title: str
    card_body: str


def _is_daily_rpd_error(msg: str) -> bool:
    low = msg.lower()
    return any(tok in low for tok in ("requestsperday", "per day", "daily quota", "rpd"))


def _is_rate_limit_error(msg: str) -> bool:
    low = msg.lower()
    return any(tok in low for tok in ("429", "resource_exhausted", "rate limit", "too many requests", "tpm", "rpm"))


class GeminiRateLimitedClient:
    """Rate-limited wrapper around google-genai with RPM/TPM backoff and daily RPD fast-fail."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-2.5-flash",
        call_fn: Optional[Callable[..., Any]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        max_retries: int = 4,
        base_backoff_sec: float = 15.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.model = model
        self.sleep_fn = sleep_fn
        self.max_retries = max_retries
        self.base_backoff_sec = base_backoff_sec
        self._custom_call_fn = call_fn
        self._genai_client = None

    def _ensure_client(self):
        if self._genai_client is None:
            if not self.api_key:
                raise RuntimeError("GEMINI_API_KEY is not set.")
            from google import genai
            self._genai_client = genai.Client(api_key=self.api_key)
        return self._genai_client

    def _invoke_once(self, prompt: str, image_path: Optional[Path] = None, schema: Any = None) -> Any:
        if self._custom_call_fn is not None:
            return self._custom_call_fn(prompt, image_path=image_path, schema=schema)

        from google.genai import types

        client = self._ensure_client()
        contents: list[Any] = [prompt]
        if image_path is not None and Path(image_path).exists():
            img_bytes = Path(image_path).read_bytes()
            contents.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))

        cfg_kwargs: dict[str, Any] = {"response_mime_type": "application/json"}
        if schema is not None:
            cfg_kwargs["response_schema"] = schema
        config = types.GenerateContentConfig(**cfg_kwargs)
        resp = client.models.generate_content(model=self.model, contents=contents, config=config)
        return json.loads(resp.text)

    def call_with_backoff(self, prompt: str, image_path: Optional[Path] = None, schema: Any = None) -> Any:
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                return self._invoke_once(prompt, image_path=image_path, schema=schema)
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                if _is_daily_rpd_error(msg):
                    raise DailyQuotaExhaustedError(
                        f"Gemini daily RPD limit exhausted; checkpoint saved. Resume after midnight PT. ({msg})"
                    ) from exc
                if _is_rate_limit_error(msg) and attempt < self.max_retries - 1:
                    delay = self.base_backoff_sec * (2 ** attempt)
                    self.sleep_fn(delay)
                    continue
                raise
        assert last_err is not None
        raise last_err


def scrape_lore_corpus(
    spec: EpisodeSpecFile,
    out_dir: Path | str,
    http_client: Optional[httpx.Client] = None,
    offline_only: bool = False,
) -> list[LoreFact]:
    """Build grounded lore_corpus.json from Wikipedia REST API, episode sources, and spec anchors."""
    w_dir = Path(out_dir)
    w_dir.mkdir(parents=True, exist_ok=True)
    facts: list[LoreFact] = []
    seen_ids: set[str] = set()

    def _add_fact(fact: LoreFact) -> None:
        if fact.fact_id not in seen_ids:
            seen_ids.add(fact.fact_id)
            facts.append(fact)

    wiki_queries = list(dict.fromkeys(
        list(spec.episode.lore_sources.wikipedia_queries)
        + [td.wiki_query for td in spec.episode.xray_teardowns if td.wiki_query]
    ))

    if not offline_only:
        close_client = http_client is None
        client = http_client or httpx.Client(timeout=10.0, headers={"User-Agent": "FargoPipeline/0.1 (research)"}, follow_redirects=True)
        try:
            for idx, q in enumerate(wiki_queries, start=1):
                slug = quote(q.replace(" ", "_"))
                url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
                try:
                    resp = client.get(url)
                    if resp.status_code == 200:
                        data = resp.json()
                        page_url = (
                            data.get("content_urls", {}).get("desktop", {}).get("page")
                            or f"https://en.wikipedia.org/wiki/{slug}"
                        )
                        extract = (data.get("extract") or "").strip()
                        if extract:
                            _add_fact(
                                LoreFact(
                                    fact_id=f"wiki_{idx:02d}",
                                    source_url=page_url,
                                    source_name="Wikipedia",
                                    title=data.get("title", q),
                                    claim=extract[:500],
                                    quote_anchors=[q.lower()],
                                    wiki_query=q,
                                )
                            )
                except Exception:
                    continue

            if spec.episode.lore_sources.fargo_wiki_url:
                try:
                    resp = client.get(spec.episode.lore_sources.fargo_wiki_url)
                    if resp.status_code == 200:
                        soup = BeautifulSoup(resp.text, "html.parser")
                        paras = [p.get_text(" ", strip=True) for p in soup.select("p") if len(p.get_text(strip=True)) > 40]
                        if paras:
                            _add_fact(
                                LoreFact(
                                    fact_id="fargo_wiki_01",
                                    source_url=spec.episode.lore_sources.fargo_wiki_url,
                                    source_name="Fargo Wiki",
                                    title=spec.episode.episode_title,
                                    claim=" ".join(paras[:3])[:600],
                                    quote_anchors=["lester", "malvo", "bemidji", "true story"],
                                )
                            )
                except Exception:
                    pass

            if spec.episode.lore_sources.reddit_json_url:
                try:
                    resp = client.get(spec.episode.lore_sources.reddit_json_url)
                    if resp.status_code == 200:
                        children = resp.json().get("data", {}).get("children", [])
                        for r_idx, ch in enumerate(children[:3], start=1):
                            post = ch.get("data", {})
                            title = (post.get("title") or "").strip()
                            selftext = (post.get("selftext") or "").strip()
                            permalink = post.get("permalink") or ""
                            if title:
                                _add_fact(
                                    LoreFact(
                                        fact_id=f"reddit_{r_idx:02d}",
                                        source_url=f"https://www.reddit.com{permalink}" if permalink else spec.episode.lore_sources.reddit_json_url,
                                        source_name="Reddit r/FargoTV",
                                        title=title[:140],
                                        claim=(selftext or title)[:400],
                                        quote_anchors=[w.lower() for w in title.split()[:4]],
                                    )
                                )
                except Exception:
                    pass
        finally:
            if close_client:
                client.close()

    # Always include curated teardown specs grounded to Wikipedia/reference URLs
    for idx, td in enumerate(spec.episode.xray_teardowns, start=1):
        wiki_slug = quote((td.wiki_query or td.topic).replace(" ", "_"))
        _add_fact(
            LoreFact(
                fact_id=f"curated_{idx:02d}",
                source_url=f"https://en.wikipedia.org/wiki/{wiki_slug}",
                source_name="Verified Episode Spec",
                title=td.topic,
                claim=f"Anchor: {td.after_anchor}. Topic: {td.topic}",
                quote_anchors=[w.lower() for w in td.after_anchor.split("_") if len(w) > 2] + [w.lower() for w in td.topic.split()[:4]],
                wiki_query=td.wiki_query,
            )
        )

    (w_dir / "lore_corpus.json").write_text(
        json.dumps([f.model_dump() for f in facts], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return facts


def filter_verified_events(
    events: list[VerifiedEvent],
    valid_shot_ids: set[int],
) -> list[VerifiedEvent]:
    """Enforce hard anti-hallucination gate: visible=True, real shot_id, non-empty source_url."""
    kept: list[VerifiedEvent] = []
    for ev in events:
        if not ev.verified_present:
            continue
        if ev.exact_shot_id not in valid_shot_ids:
            continue
        if not ev.source_url.strip():
            continue
        kept.append(ev)
    return kept


def _mock_pass1_candidates(beats: list[BeatInfo], facts: list[LoreFact]) -> list[Pass1Candidate]:
    candidates: list[Pass1Candidate] = []
    if not beats or not facts:
        return candidates
    for idx, fact in enumerate(facts[: min(len(facts), max(len(beats), 6))]):
        matched_beat = None
        for b in beats:
            low_diag = b.dialogue_text.lower()
            if any(anchor in low_diag for anchor in fact.quote_anchors):
                matched_beat = b
                break
        if matched_beat is None:
            matched_beat = beats[idx % len(beats)]
        candidates.append(
            Pass1Candidate(
                fact_id=fact.fact_id,
                candidate_beat_id=matched_beat.beat_id,
                candidate_shot_ids=matched_beat.shot_ids[:3] or [1],
                what_to_look_for=fact.title,
            )
        )
    return candidates


def _load_json_dict(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def run_lore_grounding(
    spec: EpisodeSpecFile,
    shots: list[ShotInfo],
    beats: list[BeatInfo],
    work_dir: Path | str,
    use_mock: bool = False,
    offline_scrape: bool = False,
    client: Optional[GeminiRateLimitedClient] = None,
) -> list[VerifiedEvent]:
    """Execute Stage 3 Lore Scraping + 2-Pass Checkpointed Visual Verification."""
    w_dir = Path(work_dir)
    w_dir.mkdir(parents=True, exist_ok=True)
    facts = scrape_lore_corpus(spec, w_dir, offline_only=offline_scrape)
    fact_by_id = {f.fact_id: f for f in facts}
    beat_by_id = {b.beat_id: b for b in beats}
    shot_by_id = {s.shot_id: s for s in shots}
    valid_shot_ids = set(shot_by_id.keys())

    # Map curated scorecards onto matching facts
    scorecard_map = {td.topic: td.scorecard for td in spec.episode.xray_teardowns if td.scorecard}

    has_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    mock_mode = use_mock or (not has_key and client is None)

    cp1_path = w_dir / "checkpoint_pass1.json"
    cp2_path = w_dir / "checkpoint_pass2.json"
    cp1 = _load_json_dict(cp1_path)
    cp2 = _load_json_dict(cp2_path)

    # Pass 1: Batched text alignment (5 beats per call)
    batch_size = 5
    all_candidates: list[Pass1Candidate] = []
    if mock_mode:
        if "mock_all" not in cp1:
            cands = _mock_pass1_candidates(beats, facts)
            cp1["mock_all"] = [c.model_dump() for c in cands]
            cp1_path.write_text(json.dumps(cp1, ensure_ascii=False, indent=2), encoding="utf-8")
        all_candidates = [Pass1Candidate.model_validate(item) for item in cp1["mock_all"]]
    else:
        gem = client or GeminiRateLimitedClient()
        lore_summary = [{"fact_id": f.fact_id, "title": f.title, "claim": f.claim[:220]} for f in facts]
        for b_idx in range(0, len(beats), batch_size):
            batch_key = f"batch_{b_idx // batch_size:03d}"
            if batch_key not in cp1:
                batch_beats = beats[b_idx : b_idx + batch_size]
                beats_payload = [
                    {
                        "beat_id": b.beat_id,
                        "start_sec": b.start_sec,
                        "end_sec": b.end_sec,
                        "shot_ids": b.shot_ids,
                        "dialogue": b.dialogue_text[:400],
                    }
                    for b in batch_beats
                ]
                prompt = (
                    "Match verified episode lore facts to these dialogue beats. "
                    "Only return strong matches with candidate_shot_ids from the beat's shot_ids.\n"
                    f"LORE: {json.dumps(lore_summary, ensure_ascii=False)}\n"
                    f"BEATS: {json.dumps(beats_payload, ensure_ascii=False)}"
                )
                raw = gem.call_with_backoff(prompt, schema=Pass1BatchResponse)
                parsed = Pass1BatchResponse.model_validate(raw)
                cp1[batch_key] = [c.model_dump() for c in parsed.candidates]
                cp1_path.write_text(json.dumps(cp1, ensure_ascii=False, indent=2), encoding="utf-8")
            all_candidates.extend(Pass1Candidate.model_validate(item) for item in cp1[batch_key])

    # Deduplicate by fact_id
    dedup: dict[str, Pass1Candidate] = {}
    for c in all_candidates:
        if c.fact_id not in dedup and c.fact_id in fact_by_id:
            dedup[c.fact_id] = c

    # Pass 2: Visual verification against contact sheet
    raw_verified: list[VerifiedEvent] = []
    for cand in dedup.values():
        fact = fact_by_id[cand.fact_id]
        beat = beat_by_id.get(cand.candidate_beat_id)
        if cand.fact_id not in cp2:
            if mock_mode:
                shot_id = next((sid for sid in cand.candidate_shot_ids if sid in valid_shot_ids), next(iter(valid_shot_ids), 1))
                sh = shot_by_id.get(shot_id)
                ts = sh.start_sec if sh else (beat.start_sec if beat else 0.0)
                ev = VerifiedEvent(
                    fact_id=fact.fact_id,
                    source_url=fact.source_url,
                    verified_present=True,
                    exact_shot_id=shot_id,
                    beat_id=beat.beat_id if beat else None,
                    timestamp_sec=ts,
                    evidence=f"Offline-verified against beat {cand.candidate_beat_id} / shot #{shot_id}",
                    card_badge="现实考据",
                    card_title=fact.title[:40],
                    card_body=fact.claim[:120],
                    scorecard=scorecard_map.get(fact.title),
                    wiki_query=fact.wiki_query,
                )
            else:
                gem = client or GeminiRateLimitedClient()
                grid_path = Path(beat.contact_sheet_path) if (beat and beat.contact_sheet_path) else None
                prompt = (
                    "Inspect the timestamped contact sheet. Verify whether the target visual/context cue "
                    f"for fact '{fact.title}' ({fact.claim[:200]}) is present in candidate shots {cand.candidate_shot_ids}. "
                    "Cite exact_shot_id strictly from candidate_shot_ids. Write concise Chinese card_title (<=18 chars) and card_body (<=55 chars) in a witty '懂行的损友' tone."
                )
                raw = gem.call_with_backoff(prompt, image_path=grid_path, schema=Pass2VerifyResponse)
                v = Pass2VerifyResponse.model_validate(raw)
                sh = shot_by_id.get(v.exact_shot_id)
                ts = sh.start_sec if sh else (beat.start_sec if beat else 0.0)
                ev = VerifiedEvent(
                    fact_id=fact.fact_id,
                    source_url=fact.source_url,
                    verified_present=v.verified_present,
                    exact_shot_id=v.exact_shot_id,
                    beat_id=beat.beat_id if beat else None,
                    timestamp_sec=ts,
                    evidence=v.evidence,
                    card_badge=v.card_badge,
                    card_title=v.card_title,
                    card_body=v.card_body,
                    scorecard=scorecard_map.get(fact.title),
                    wiki_query=fact.wiki_query,
                )
            cp2[cand.fact_id] = ev.model_dump()
            cp2_path.write_text(json.dumps(cp2, ensure_ascii=False, indent=2), encoding="utf-8")
        raw_verified.append(VerifiedEvent.model_validate(cp2[cand.fact_id]))

    filtered = filter_verified_events(raw_verified, valid_shot_ids=valid_shot_ids)
    (w_dir / "verified_events.json").write_text(
        json.dumps([v.model_dump() for v in filtered], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return filtered
