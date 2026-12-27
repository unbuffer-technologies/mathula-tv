"""The full dub at natural Zulu pace: every sentence asked for its length, no lead after a full stop, stuttering clips scored down."""
from mathula_tv import natural_pace as npace
from mathula_tv import omnivoice_tts as ot
from mathula_tv import zulu_pace as zp
from test_omnivoice_natural import GROUP, ScriptedClient, _backend, _span_audio

TABLE_VOICE = ({"normal": 1.0, "coef": [0.0]}, {"coef": [0.0, 1.0, 0.0], "overhead": 0.5})


def test_a_stuttering_clip_is_counted():
    assert npace.stutters("And and and and it was expected that at some point") == 3
    assert npace.stutters("Gordon Hill Lewis took over from John Steenhuisen.") == 0


def test_nothing_leads_in_after_a_full_stop_or_a_question():
    assert not npace.leads_in("Sawubona baba.")
    assert not npace.leads_in("Uphi?")
    assert npace.leads_in("Sawubona baba,")
    assert not npace.leads_in(None)


def test_every_sentence_is_asked_for_its_natural_length(tmp_path, monkeypatch):
    monkeypatch.setattr(npace, "models", lambda job_root: TABLE_VOICE)
    monkeypatch.setattr(zp, "speech_s", lambda text, table: 0.4 * len(text.split()))
    monkeypatch.setattr(npace, "off", lambda words, table: 0.0)
    client = ScriptedClient(lambda call, ref: [_span_audio(), _span_audio()])
    backend = _backend(tmp_path, client)
    backend.natural_pace = True
    backend.speak(GROUP, ["Okokuqala kuhle kakhulu impela.", "Kunjalo nje impela yena."], [150], "job")
    asked = client.pins[0]
    assert asked and all(a and a > 0 for a in asked)
    assert client.requests[0]["spans"][1].startswith("Kunjalo")          # no lead-in after the full stop


def test_a_take_off_the_pace_is_drawn_again_up_to_eight(tmp_path, monkeypatch):
    monkeypatch.setattr(npace, "models", lambda job_root: TABLE_VOICE)
    monkeypatch.setattr(zp, "speech_s", lambda text, table: 0.4 * len(text.split()))
    monkeypatch.setattr(npace, "off", lambda words, table: 0.3)          # every take is 30% off
    client = ScriptedClient(lambda call, ref: [_span_audio()])
    backend = _backend(tmp_path, client)
    backend.natural_pace = True
    report = backend.speak(GROUP, ["Sawubona baba kunjani wena."], [], "job")[3]
    assert report["takes"] == npace.TAKES


def test_the_take_at_pace_wins_over_a_cleaner_one_off_it():
    scores = [{"score": 9.0, "natural_off": 0.06}, {"score": 6.5, "natural_off": 0.16}]
    assert ot.pick_take(scores) == 0


def test_a_one_word_line_is_left_to_the_voice(monkeypatch):
    monkeypatch.setattr(zp, "speech_s", lambda text, table: 0.4 * len(text.split()))
    assert npace.asked("Yebo.", *TABLE_VOICE) is None
    assert npace.off([{"text": "Yebo.", "start": 0.0, "end": 1.0}], TABLE_VOICE[0]) == 0.0
    assert npace.asked("Sawubona baba kunjani wena.", *TABLE_VOICE) > 0


def test_the_estimate_of_an_asked_line_is_the_asked_length_less_the_overhead(monkeypatch):
    from mathula_tv import voice_estimator as ve

    monkeypatch.setattr(zp, "load", lambda work: (TABLE_VOICE[0], {"coef": [0, 1, 0], "overhead": 1.5}))
    monkeypatch.delenv("OMNIVOICE_NATURAL_PACE", raising=False)
    assert ve.asked_total(6.0) is None
    monkeypatch.setenv("OMNIVOICE_NATURAL_PACE", "1")
    total = ve.asked_total(6.0)
    times = [t for t in ve.layout("Sawubona baba kunjani wena", total, ve.ASKED_LEAD_S, ve.ASKED_TAIL_S) if t]
    assert abs((times[-1][1] - times[0][0]) - 4.5 * ve.ASKED_SPOKEN) < 0.2 and abs(times[0][0] - 0.18) < 0.01


def test_the_submit_hears_the_voice_as_the_finish_draws_it():
    from types import SimpleNamespace

    from mathula_tv.dub_workbench import voiced_as_finished

    client = SimpleNamespace(estimator=True, default_generation={"num_step": 16})
    backend = SimpleNamespace(natural_pace=True, measure_all_takes=False, client=client)
    with voiced_as_finished(backend):
        assert client.estimator is False and client.default_generation["num_step"] == ot.DEFAULT_NUM_STEP and backend.measure_all_takes
    assert client.estimator is True and client.default_generation["num_step"] == 16 and not backend.measure_all_takes
    backend.natural_pace = False
    with voiced_as_finished(backend):
        assert client.estimator is True


def test_without_the_setting_nothing_is_asked(tmp_path):
    client = ScriptedClient(lambda call, ref: [_span_audio()])
    _backend(tmp_path, client).speak(GROUP, ["Sawubona baba."], [], "job")
    assert client.pins == [None]


def test_a_new_voice_has_it_off(tmp_path):
    assert _backend(tmp_path, ScriptedClient(lambda call, ref: [])).natural_pace is False
