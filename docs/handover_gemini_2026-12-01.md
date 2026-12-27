# Mathula TV: handover for Gemini (2026-12-01)

You are taking over work on the Mathula TV English to isiZulu news-dubbing pipeline. This note says what the system is, how to run it, what was done in the last sessions, what is open, and how the owner likes to work. Read "Working rules" before you change anything.

Repo: `C:\mathula-tv` (branch `upgrade/v13.19.10-coordinated-cluster`). The production server is reached with `ssh mathula` from PowerShell only (Git Bash ssh is denied). Server checkout: `~/mathula-tv`, data under `~/mathula-tv/working`.

## 1. What the system does

An English news clip (1 to 20 minutes, one to three speakers) goes in. A dubbed isiZulu video comes out, with the Zulu speech starting and stopping with the English speaker, plus TikTok posting files (caption, cover, hashtags, keywords, SEO json).

Stages for one job:
1. `submit <youtube or x.com link>` downloads the video and metadata.
2. upload, then `transcribe` (cloud speech service, Whisper plus diarization; Azure STT shows up in old code paths).
3. `native-translate --pass 1`: restores the English transcript (uses the video's own captions); Gemini.
4. `dub_production` (the agent): an LLM agent (Gemini, `gemini-3.8-flash`) writes the Zulu, unit by unit, and measures it with the voice. This is the long, expensive step.
5. `dub_finish`: renders the voice for every unit, mixes it, makes the hook edit and footer, and writes `final_dubbed_<job>.mp4` and the posting files.

The voice is OmniVoice (non-autoregressive diffusion TTS, cloned from the speaker's own audio) on Cloud Run with an L4 GPU. It fixes a sentence's total length first, then fits the words into it. Azure TTS is retired; some Azure-era code is still present.

## 2. How to run a job (on the server)

```bash
cd ~/mathula-tv; set -a; . ./.env; set +a
export PYTHONPATH=src OMNIVOICE_SPAN_SENTENCES=fill MATHULA_DRAWS_PER_DAY=300 MATHULA_REMASTER_ENGLISH=1 GEMINI_THINKING=medium
C=".venv/bin/python -m mathula_tv.cli"
JOB=$($C submit "<link>" | tail -1)
# upload the audio (one-liner used so far):
.venv/bin/python -c "from mathula_tv.config import load_settings; from mathula_tv.orchestrator import Orchestrator; app=Orchestrator(load_settings()); job=app.jobs.load('$JOB'); app.upload(job) if 'upload' not in job.completed_stages else None; print(app.jobs.load('$JOB').state)"
$C transcribe $JOB --live-operation
$C native-translate $JOB --pass 1 --live-operation
nohup .venv/bin/python -u -m mathula_tv.dub_production --job $JOB --run-id live-1 --mode live --no-reflect --no-judge --no-render > night/live-1.log 2>&1 &
# when that ends (exit 0 = bar met, 2 = below the bar, video is still made):
.venv/bin/python -u -m mathula_tv.dub_finish --job $JOB --run live-1
```

Notes:
- Always run the agent with `--no-render` and run `dub_finish` as a separate process. The inline finish grew to 6.5 GB and the kernel OOM-killed it (the server has 6.9 GB RAM).
- Run one job at a time. Two at once share the 4 voice copies and the shared files have no locks (see section 6).
- If a speaker label was wrong in the transcript, rebuild with `$C repair-speaker-turns $JOB --live-operation`, then redo pass 1 and the agent under a new run id. An older run's submission no longer fits a rebuilt transcript, so `dub_finish` on it fails with "own no sentence of the source".
- Run data: `working/experience/runs/<run-id>/<job8>/r1/` (`submission.json`, `scorecard.json`, `trace.jsonl`, `agent_summary.json`, `production_report.json`, `agent_state.json`). `trace.jsonl` cuts tool results at 3000 characters.
- YouTube submit: if it fails with "The page needs to be reloaded", the cookies file is stale. Run `export MATHULA_TV_YOUTUBE_COOKIES_FILE=` (empty) for that shell; public videos work without cookies. yt-dlp rewrites a cookies file it is given each time it runs, which is why the file keeps changing.

## 3. The agent harness (where most of the logic is)

Files: `src/mathula_tv/dub_agent.py` (loop, prompt, unmet targets), `dub_workbench.py` (tools: `check_text(s)`, `measure_tts(_batch)`, `submit_dub`, scoring), `dub_submission.py`, `episode_scoring.py`, `budget_governor.py`, `dub_production.py`.

- The agent writes one Zulu text per unit (a unit is a speaker turn window). `submit_dub` synthesizes and scores everything: collisions, overruns ("rushed"), gate failures, dead air, units ending early.
- Budget phases (`budget_governor.py`): draft deadline, normal, soft (70%), final (last reserve; only `submit_dub` and `get_submission` allowed), over. "free" budget is 200 turns or 8M tokens.
- `unmet_targets` lists what is still wrong and the harness pushes back (bounded, default 2 pushbacks). It now includes: cross-speaker collisions, collisions, overruns, gate failures, meaning loss, rare built words kept without a reason, units ending more than 1 s before the speaker stops, and dead air above the bar.
- Evidence given to the agent: `english_left_out` (words the English remaster dropped but the speaker said), `units_ending_early`, `built_words` and `built_words_unexplained` (long agglutinated forms like `useyiphini` that real text almost never writes).
- The agent's conversation is saved in `agent_state.json`. To ask the agent why it did something, load those messages, append one question, and make a single `complete()` call with no tools (see `feedback_ask_the_agent_why` in memory if you have it).

## 4. What was done in the last sessions

Committed (`8ce51a4`, `d6d6c21`):
- dropped-words evidence (`dropped_words.py`), built-form evidence (`built_forms.py`), n-gram followers/preceders, finish gates for units ending over 1 s early and for rare built words.
- `we-EFF` fix: fused acronyms get a hyphen (`abbreviations.py`), the Azure-era pronunciation dictionary is removed from the OmniVoice path (`native_dub._native_dub_rules_only_text`, rules only: figures, years, times, dates, honorifics), and EFF is primed from the speaker again.

Uncommitted (all deployed to the server and working):
- `omnivoice_tts.py`: tail cut at the end of a span (`tail_s = min((end_word + start_next)/2, end_word + keep_tail)`), multi-word follow, `is_acronym` handling in name matching.
- `transcript_merge.py`: new repair `_repair_mid_sentence_speaker_flicker`. A short phrase (4 s or less, 12 words or fewer) that the diarizer gave to the other speaker, sitting inside one unbroken sentence the same speaker says on both sides (gaps 0.35 s or less, no sentence end), goes back to the surrounding speaker. Found on job dbb3fe16 at 0:39 ("your viewers" had the host's voice). Applied to jobs dbb3fe16 and f6249477.
- `dub_submission.py` / `dub_workbench.py`: window overlaps of 500 ms or less are snapped (the later unit starts where the earlier ends) instead of rejecting the whole submission.
- `budget_governor.py` / `dub_agent.py`: a submission rejected in the final phase gives its turn back (at most twice) and the agent is told to fix it and resubmit; a reminder to submit every 20 turns without an accepted submission while units are still off; prompt now says submit after every measured round.
- `dub_production.py` / `dub_agent.py`: `unmet_at_end` is computed from the submission that is actually rendered; `met_bar` is true only if nothing is unmet.
- Tests: `tests/test_transcript_merge.py`, `tests/test_budget_governor.py`, `tests/test_omnivoice_natural.py`. Run with `PYTHONPATH=src python -m pytest <files> -q -p no:warnings`. Known unrelated failures: `tests/test_exact_final_block_boundary.py` (old `aggregate_cadence_qc` import) and several in `tests/test_production_pipeline.py` (autocorrection precondition).

Job state at handover:
- `dbb3fe16e29e4ac390bb5cb822ab3d85` (5 min clip): run `live-2` met the bar (47 turns, 0 collisions, 1.0% dead air). New video downloaded as `final_dubbed_dbb3fe16..._live-2.mp4`.
- `f6249477bf8740ea91fab4c74c492398` (19 min, 46 units): `live-1` (old speaker labels, 20 units ending early), `live-2` (failed: ended on the unmeasured first draft with 9 collisions, 11 rushed; this led to the harness fixes above), `live-3` (90 turns, 0 collisions, 0 rushed, 2.0% dead air, but 18 units end 1 to 5 s early, so it did not meet the bar). Video: `final_dubbed_f6249477..._live-3.mp4`.
- `20ea213dd70d48c4b0c74f5899e1b7cf`: 7 large units, harness says 0 rushed; the owner says it sounds rushed. Not investigated yet.
- `8GapJhjV5tE` (YouTube, 675 s): not submitted yet (the cookies problem above).
- Finished videos are copied to `C:\mathula\mathula-tv\New folder` (use explicit destination filenames; a player may lock the old file).

## 5. Open problems

1. Rushing. "Rushing is absolutely forbidden" (the owner). 2026-12-03: the per-unit pace pin (`pace_from_match`) was REMOVED: every unit is asked for speed 1.0 and the reference clip alone sets the voice's pace and cadence, so the choice of reference is what decides rushing (see the reference audition work). The harness's "rushed" flag is the overrun against the window (`required_speed_percent`); nothing measures a unit spoken faster than the reference. Job 20ea213d is the test case. Ask for a timestamp where it rushes before designing a measure, and do not use corpus percentiles (see rules).
2. Units ending early in f6249477 `live-3` (18 units, up to 5 s of silence while the speaker talks). The agent stopped with them open. Find out why the harness did not keep pushing back (read `trace.jsonl`, or interview the agent).
3. Swallowed or breathy sentence ends (for example "imbala" at 1:25 of an earlier job). 12 of 14 takes swallowed the full stop. Proposed, not built: score draws by the room left after the last word, and follow a span with a real following sentence instead of the decoy word "Futhi".
4. Two jobs concurrently: analysed and deferred (needs file locks around `corpus.json`, the experience ledger and `voice_scale.json`; a one-finish-at-a-time lock; a 4 GB swap file).
5. Azure is still referenced in 104 source files and 169 test files (the entity-inventory step in name research still calls Azure OpenAI and gets a 401, then skips safely). Removing it was started only for the pronunciation dictionary.
6. YouTube cookies: optional copy-per-run so yt-dlp never rewrites the owner's file.
7. Nothing from this session is committed. Commit narrowly (the repo has deleted tarballs, scratch files and unrelated modified scripts in `git status`; do not sweep them in). Use the trailer your harness requires. Never `git stash` in this repo.

## 6. Working rules from the owner

- Fix the general mechanism, never one reported instance ("I don't like patch work"). No hardcoded word lists for one clip.
- The ear is the gate. No percentile caps or density counts decide quality; counts of pace, syllables and recogniser scores have failed before. The owner is not a Zulu speaker: Zulu quality goes to an LLM judge, and ear checks cover code-switching, names and pronunciation.
- Silence while the English speaker's lips still move is a defect. Close it with words the speaker really said, never filler.
- Names the speaker says are primed from the speaker's own audio and kept in their spelling. Acronyms are read as written.
- Tokens are limited. One agent run at a time; no speculative runs or renders; diagnose from existing traces and files first; say what a run costs before starting it. A run that is 95% cached is not a cost problem.
- When the agent ignores evidence, ask it why before adding more evidence; fix the rule that gave it permission.
- Report outcomes plainly, including failures. If you find an earlier statement of yours was wrong, say so.
- Server work from PowerShell with script files (inline quoting breaks); write scripts with LF line endings (`.Replace("`r","")`); do not use `pkill -f` from the same shell.
- Do not commit, push, delete runs or start jobs unless asked.
