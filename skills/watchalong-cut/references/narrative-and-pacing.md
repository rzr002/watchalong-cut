# First-Time-Viewer Narrative, Pacing & Fact-Checking Guide

Technical sync gets a video to "playable." Narrative discipline decides whether a human actually
enjoys watching it past minute 4.

---

## 1. The First-Time-Viewer Law (Zero Omniscient Spoilers)

AI models trained on episode summaries naturally narrate from an omniscient essay vantage point.
That ruins suspense for anyone watching the episode for the first time.

### Failure Patterns to Eliminate
- **Premature Naming**: Referring to an unnamed mysterious character by their full name before the
  episode introduces them. Use descriptive labels ("the mystery driver") until the on-screen
  reveal, then announce the name once.
- **Forward Callback Spoilers**: Explaining at minute 4 that "this wall poster appears three times:
  now, when he loses control in the basement, and right before he stages his injury." A first-time
  viewer has no idea what those future scenes are — and you just spoiled the episode's climax.
- **Season-Level Meta Spoilers**: Saying "remember this gun/wound, it decides the brothers' fate
  all season" or "classic TV death flag." Keep tension inside the current moment.
- **Chronological Inversion**: Placing a freeze-frame teardown from timestamp `789s` *before* the
  `705s` scene leading into it. Freeze-frames must strictly follow monotonic source chronology.

### Programmatic Zero-Spoiler Guardrail
Add a deterministic assertion before TTS synthesis so spoilers fail in <1 second rather than
wasting 15 minutes of voice rendering:

```python
def assert_zero_spoilers(segments, events, reveal_gates):
    # Track which reveal seg_ids have been passed.
    # Assert no forbidden character name or future-event keyword appears
    # in narration_text or early X-Ray cards before its reveal_seg_id.
    ...
```

---

## 2. Cutting Dry Exposition vs. Keeping High-Value Acting

Viewers click a watch-along to experience **tension, comedy, and standout performances**, not
90 seconds of flat domestic small talk or routine exposition.

- **Keep at full strength (`PLAY_VERBATIM`, <=7.6s shot-aligned alternating-crop chunks)**:
  - Confrontations, power shifts, iconic monologues, deadpan black comedy, and sharp detective
    deductions.
- **Compress aggressively (`VO_OVER_FOOTAGE`, 1–2 punchy sentences)**:
  - Repetitive bickering, slow travel/setup scenes, routine office chatter. Summarize the setup in
    10–15 seconds of VO, then drop into the single sharpest punchline clip with original audio.
- **Never skip causal bridges**:
  - Whenever you cut between two distant timestamps, verify a viewer who has never seen the show
    can still answer *why* Character A just walked into Room B or *how* Detective C got Suspect D's
    name. If not, add a crisp 8–12 second bridge VO over the connecting footage.

---

## 3. Differentiated Prop & Easter-Egg Fact-Checking

Generic plot recaps are interchangeable. What differentiates a high-retention breakdown is
**verifiable, non-obvious production and real-world detail**:

1. **Visual Frame Proof First**: Extract the actual 1080p frame and inspect it before writing a
   line. Never claim a chalkboard says X or a fish swims right unless you visually verified the
   extracted JPG.
2. **Primary-Source URL Verification**: Confirm historical cases, real geography, prop origins,
   and literary/film references against primary sources (Wikipedia, production interviews, real
   archives) with HTTP 200 verification.
3. **Never Over-Claim Attribution**: If production credits confirm the showrunner and production
   designers commissioned a custom prop, credit the team accurately rather than guessing an
   unverified individual illustrator's name.
4. **Earned Callbacks Only**: At a prop's first appearance, unpack its *real-world origin, design
   craft, and immediate psychological meaning* — leave at most a one-line non-spoiler hook ("keep
   an eye on this frame"), and deliver the thematic payoff *only* when the later shots actually
   land on screen.
