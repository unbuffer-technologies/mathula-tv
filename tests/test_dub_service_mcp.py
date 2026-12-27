from pathlib import Path

from mathula_tv import dub_service_mcp as svc

JOB = "3eccd6b4b02041e389f9b09ba5c7877a"


def _fake(root: Path, calls: list, fail_at: str | None = None):
    def runner(argv, log, env, beat=None):
        calls.append(list(argv))
        joined = " ".join(map(str, argv))
        stage = ("submit" if " submit " in joined else "upload" if "-c" in argv else "transcribe" if " transcribe " in joined else "pass1" if "native-translate" in joined else "agent" if "dub_production" in joined
                 else "finish" if "dub_finish" in joined else "repair" if ("dub_hole_repair" in joined or "language_repair" in joined) else "reword" if "dub_reword" in joined else "audio")
        job_root = root / "working" / "jobs" / JOB
        if stage == "submit":
            Path(log).write_text("x\n" + JOB + "\n")
        elif stage == "transcribe":
            (job_root / "analysis").mkdir(parents=True, exist_ok=True)
            (job_root / "analysis" / "azure_diarization.json").write_text("{}")
        elif stage == "pass1":
            (job_root / "native_dub").mkdir(parents=True, exist_ok=True)
            (job_root / "native_dub" / "pass1_restored_transcript.json").write_text("{}")
        elif stage == "finish":
            (job_root / "output").mkdir(parents=True, exist_ok=True)
            (job_root / "output" / f"dubbed_master_{JOB}.mp4").write_text("m")
            (job_root / "output" / f"final_dubbed_{JOB}.mp4").write_text("f")
            (job_root / "output" / "tiktok_caption_zu_x.txt").write_text("c")
        if stage == fail_at:
            Path(log).write_text("boom\nsecond line\n")
            return 1
        if stage != "submit":
            Path(log).write_text("ok\n")
        return 2 if stage == "agent" else 0
    return runner


def test_one_call_runs_every_stage_in_order_and_answers_with_where_the_audio_is(tmp_path: Path) -> None:
    calls: list = []
    seen: list = []
    pipe = svc.Pipeline(tmp_path, runner=_fake(tmp_path, calls), python="py", env={})
    answer = pipe.dub("https://www.youtube.com/watch?v=abc", progress=lambda s, f, m: seen.append(s))
    assert answer["ok"] and answer["audio"].endswith(f"dubbed_audio_{JOB}.wav") and answer["video_nohook"].endswith(f"dubbed_master_{JOB}.mp4")
    assert answer["job_id"] == JOB and answer["below_the_bar"] is True and answer["tiktok_files"] == {"caption": str(tmp_path / "working/jobs" / JOB / "output/tiktok_caption_zu_x.txt")}
    kinds = [("submit" if "submit" in c else "agent" if "mathula_tv.dub_production" in c else "finish" if "mathula_tv.dub_finish" in c else "other") for c in calls]
    assert kinds[0] == "submit" and kinds.index("agent") < kinds.index("finish")
    assert any("mathula_tv.dub_reword" in c for c in calls) and [i for i, c in enumerate(calls) if "mathula_tv.dub_finish" in c][0] < [i for i, c in enumerate(calls) if "mathula_tv.dub_reword" in c][0]          # a swallowed syllable is reworded after the finish, before the audio
    agent = next(c for c in calls if "mathula_tv.dub_production" in c)
    assert "--fresh" in agent and "--no-render" in agent and agent[agent.index("--job") + 1] == JOB


def test_a_second_call_resumes_and_does_not_redo_finished_stages(tmp_path: Path) -> None:
    calls: list = []
    pipe = svc.Pipeline(tmp_path, runner=_fake(tmp_path, calls, fail_at="finish"), python="py", env={})
    first = pipe.dub("https://youtu.be/abc")
    assert first["ok"] is False and first["stage"] == "finish" and "boom" in first["log_tail"]
    again: list = []
    pipe2 = svc.Pipeline(tmp_path, runner=_fake(tmp_path, again), python="py", env={})
    second = pipe2.dub("https://youtu.be/abc")
    assert second["ok"] is True
    assert not any("submit" in c or "mathula_tv.dub_production" in c for c in again)                  # the earlier stages are not done twice
    assert any("mathula_tv.dub_finish" in c for c in again)
    status = pipe2.status("https://youtu.be/abc")
    assert status["next_stage"] is None and status["job_id"] == JOB


def test_a_job_id_needs_no_submit_and_a_cut_off_agent_resumes_from_its_checkpoint(tmp_path: Path) -> None:
    (tmp_path / "working" / "jobs" / JOB).mkdir(parents=True)
    run_dir = tmp_path / "working" / "experience" / "runs" / "svc-1" / JOB[:8] / "r1"
    run_dir.mkdir(parents=True)
    (run_dir / "agent_state.json").write_text("{}")
    calls: list = []
    pipe = svc.Pipeline(tmp_path, runner=_fake(tmp_path, calls), python="py", env={})
    answer = pipe.dub(JOB[:12], run_id="svc-1")
    assert answer["ok"] and not any("submit" in c for c in calls)
    agent = next(c for c in calls if "mathula_tv.dub_production" in c)
    assert "--resume" in agent and "--fresh" not in agent


def test_keys_are_stable_and_the_environment_carries_the_standing_settings(tmp_path: Path) -> None:
    assert svc.video_key(JOB) == JOB[:8] and svc.video_key("https://youtu.be/x") == svc.video_key(" https://youtu.be/x ")
    (tmp_path / ".env").write_text("GEMINI_API_KEY=abc\nexport OTHER='v'\n# c\n")
    env = svc.load_env(tmp_path)
    assert env["GEMINI_API_KEY"] == "abc" and env["OTHER"] == "v" and env["OMNIVOICE_SPAN_SENTENCES"] == "1" and env["OMNIVOICE_NATURAL_PACE"] == "1"


def test_the_grammar_repair_is_automatic_and_the_agent_repair_of_holes_only_when_asked_for(tmp_path: Path) -> None:
    calls: list = []
    pipe = svc.Pipeline(tmp_path, runner=_fake(tmp_path, calls), python="py", env={})
    assert pipe.dub("https://youtu.be/abc")["ok"]
    assert any("mathula_tv.language_repair" in c for c in calls) and not any("mathula_tv.dub_hole_repair" in c for c in calls)
    assert [i for i, c in enumerate(calls) if "mathula_tv.language_repair" in c][0] < [i for i, c in enumerate(calls) if "mathula_tv.dub_finish" in c][0] < [i for i, c in enumerate(calls) if "mathula_tv.dub_reword" in c][0]          # the fixes go in before the one finish
    assert pipe.status("https://youtu.be/abc")["next_stage"] is None
    asked: list = []
    pipe2 = svc.Pipeline(tmp_path / "second", runner=_fake(tmp_path / "second", asked), python="py", env={"MATHULA_SERVICE_REPAIR": "1"})
    (tmp_path / "second").mkdir()
    assert pipe2.dub("https://youtu.be/abc")["ok"]
    assert any("mathula_tv.dub_hole_repair" in c for c in asked) and not any("mathula_tv.language_repair" in c for c in asked)


def test_the_shipped_wording_is_read_for_meaning_and_its_doubts_answered_with_the_dub(tmp_path: Path) -> None:
    import json

    calls: list = []
    base = _fake(tmp_path, calls)

    def runner(argv, log, env, beat=None):
        code = base(argv, log, env, beat)
        if "mathula_tv.meaning_read" in argv:
            out = tmp_path / "working" / "jobs" / JOB / "output"
            (out / "meaning_read.json").write_text(json.dumps({"run": argv[argv.index("--run") + 1], "notes": ["u1 (0:04): distortion: x"]}))
        return code

    answer = svc.Pipeline(tmp_path, runner=runner, python="py", env={}).dub("https://www.youtube.com/watch?v=abc")
    assert answer["ok"] and answer["meaning_notes"] == ["u1 (0:04): distortion: x"]
    order = [next((c for c in ("mathula_tv.dub_reword", "mathula_tv.meaning_read") if c in call), None) for call in calls]
    assert order.index("mathula_tv.dub_reword") < order.index("mathula_tv.meaning_read")          # what is read is what was shipped


def test_what_is_read_after_the_dub_is_the_run_the_last_finish_shipped(tmp_path: Path) -> None:
    import json

    calls: list = []
    base = _fake(tmp_path, calls)

    def runner(argv, log, env, beat=None):
        code = base(argv, log, env, beat)
        out = tmp_path / "working" / "jobs" / JOB / "output"
        if "mathula_tv.dub_reword" in argv:          # the reword step finished a new run of its own
            (out / "last_finish.json").write_text(json.dumps({"run": "svc-new-w", "title_words": ["kumsubukeli"]}))
        if "mathula_tv.meaning_read" in argv:
            (out / "meaning_read.json").write_text(json.dumps({"run": argv[argv.index("--run") + 1], "notes": ["n"]}))
        return code

    answer = svc.Pipeline(tmp_path, runner=runner, python="py", env={}).dub("https://www.youtube.com/watch?v=abc")
    assert answer["ok"] and answer["run_id"] == "svc-new-w" and answer["title_words_to_check"] == ["kumsubukeli"] and answer["meaning_notes"] == ["n"]
    assert next(c for c in calls if "mathula_tv.meaning_read" in c)[-1] == "svc-new-w"


def test_what_the_language_repair_could_not_mend_is_answered_with_the_dub(tmp_path: Path) -> None:
    import json

    calls: list = []
    base = _fake(tmp_path, calls)

    def runner(argv, log, env, beat=None):
        code = base(argv, log, env, beat)
        if "mathula_tv.language_repair" in argv:
            out = tmp_path / "working" / "jobs" / JOB / "output"
            out.mkdir(parents=True, exist_ok=True)
            (out / "language_repair.json").write_text(json.dumps({"left": {"u1": [{"kind": "meaning", "where": "s", "what": "w"}]}, "restoration_changed_a_word": ["heard x"]}))
        return code

    answer = svc.Pipeline(tmp_path, runner=runner, python="py", env={}).dub("https://www.youtube.com/watch?v=abc")
    assert answer["language_faults_left"] == ["u1: meaning: s - w"] and answer["restoration_changed_a_word"] == ["heard x"]
