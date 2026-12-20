# Platform Compliance Filters & Honest Boundaries of AI Editing

---

## 1. Deterministic Platform Compliance Pipeline

Video platforms (Bilibili, YouTube, etc.) flag graphic violence, blood close-ups, self-harm
impacts, and explicit nudity even inside commentary videos. Handle compliance deterministically
before rendering:

1. **Frame-Verified Exclusion Zones (`FORBIDDEN_VISUAL_SPANS`)**:
   - Inspect 5x5 contact sheets (`s02_index_grids.py`) to mark exact `(start_sec, end_sec)` spans
     containing graphic impacts, explicit nudity, or self-harm.
   - Enforce `_assert_safe_span()` on every `PLAY_VERBATIM` and `VO_OVER_FOOTAGE` segment so a
     forbidden frame can never accidentally slip back in during pacing edits.
2. **Pre-Impact 2-Frame Cutoff (`IMPACT_CUTOFF_2F`)**:
   - Cut 2 frames *before* a violent impact lands, switching immediately to a safe reaction shot or
     freeze-frame while narration summarizes the outcome.
3. **Surgical Visual Filters (`src/s06_assemble_ffmpeg.py`)**:
   - `blood_desat`: targeted red-channel HSV desaturation (`hue` / `selectivecolor` / saturation
     reduction) so blood looks muted without turning the whole scene black-and-white.
   - `corpse_cool`: `-40%` saturation + subtle cool tint to tone down disturbing crime-scene shots.
   - `nudity_blur`: heavy boxblur (`boxblur=20:2`) + darkened tone on background club/adult scenes.
   - `self_harm_skip`: hard exclusion of self-injury motions; retain only safe framing before/after.
4. **ASR Sensitive-Word Lexicon (`episode_spec.yaml`)**:
   - Automatically replace platform-sensitive narration terms (e.g., graphic homicide/self-harm
     verbs) with dry, colloquial euphemisms *before* TTS synthesis, and assert zero banned tokens
     remain in `narration_text`.

---

## 2. Honest Boundaries: Where Automated Editing Hits Its Ceiling

This skill was distilled from a real project where we stopped after 3 full-episode iterations
(`v1` -> `v2` -> `v3`) because even with `0.00ms` A/V sync, local neural voiceover, zero-spoiler
structure, and mobile-readable cards, **fully automated watch-along cuts still feel subtly "off"
compared to a skilled human editor**.

Be transparent about these real limits when advising users:

| Dimension | What `watchalong-cut` Solves Reliably | Where Human Editorial Taste Still Wins |
|---|---|---|
| **Technical Sync** | Exact `0.000s` stream drift across 250+ cuts, 30/1 fps lock, no audio pops | — (solved deterministically) |
| **Research & Structure** | Shot indexing, primary-source fact verification, zero-spoiler guards, compliance cutoffs | Deciding which cultural joke or emotional beat actually lands with a live audience |
| **Pacing & Rhythm** | Automatic 50–70% original / 30–50% VO budget solving and breath-aligned captions | Micro-pauses, comedic beat timing, J/L-cut audio overlaps across scene cuts, and music swells |
| **Voice Delivery** | Warm, non-announcer local Qwen3-TTS at $0 API cost | Genuine vocal irony, sudden pitch drops, laughter, and reactive energy that matches on-screen acting |
| **Best Practical Use** | **Automated rough-cut factory, study workbench, and 80% time-saver** before human polish via `review.html` + `--rerender-seg` | Final 10–20% editorial polish in an NLE or human voiceover recording for flagship channel uploads |

If a user wants a broadcast-grade flagship film-essay channel, recommend using `watchalong-cut` as
the **research + rough-cut + compliance + card-generation engine**, then recording real human voice
or tuning J/L-cuts on the highest-leverage scenes rather than expecting zero-touch perfection.
