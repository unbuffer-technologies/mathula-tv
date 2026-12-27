from types import SimpleNamespace

from mathula_tv import omnivoice_cache as oc
from mathula_tv import omnivoice_duration as od
from mathula_tv import voice_estimator as ve

REF = SimpleNamespace(text="So we are yet to hear back.", seconds=2.4)


def test_the_length_is_the_formulas_and_commas_take_time_from_the_words():
    plain, commas = "sifike nethimba labezindaba nesixuku sabantu", "sifike, nethimba, labezindaba, nesixuku sabantu"
    pace = od.seconds_per_weight(REF.text, REF.seconds)
    a, b = ve.layout(plain, od.span_seconds(plain, pace)), ve.layout(commas, od.span_seconds(commas, pace))
    assert a[0][0] == ve.LEAD_S and a[-1][1] < od.span_seconds(plain, pace)
    assert b[0][1] - b[0][0] < a[0][1] - a[0][0]          # the same word, squeezed by the pauses
    assert ve.layout("yebo - kunjalo", 3.0)[1] is None


def test_it_answers_as_the_service_does():
    spans = ["Siyakweleta, kodwa inani ngisazolibheka.", "Yebo."]
    reply = ve.reply(spans=spans, gaps_ms=[300], reference=REF, align=True)
    parts, rate = oc.split_reply(reply)
    pace = od.seconds_per_weight(REF.text, REF.seconds)
    assert rate == ve.RATE and len(parts) == 2 and abs(len(parts[0]) / rate - od.span_seconds(spans[0], pace)) < 0.01
    assert len(reply["words"][0]) == 4 and reply["words"][1][0]["start"] > 0
    assert ve.reply(spans=spans, gaps_ms=[300], reference=REF, align=True) == reply          # the same text always measures the same


def test_a_sentence_is_shorter_than_its_generation():
    seconds = ve.sentence_seconds(["Kunenzalo futhi.", "Yingakho sixhumane ne-DIRCO."], 0.087)
    assert len(seconds) == 2 and 0.5 < seconds[0] < seconds[1]


def test_what_is_heard_comes_from_the_voice():
    backend = SimpleNamespace(client=SimpleNamespace(estimator=True))
    with ve.real_voice(backend):
        assert backend.client.estimator is False
    assert backend.client.estimator is True
    with ve.real_voice(SimpleNamespace()):
        pass


def test_a_pinned_duration_is_the_whole_output():
    reply = ve.reply(spans=["Siyakweleta kodwa."], gaps_ms=[], reference=REF, durations_s=[3.0])
    parts, rate = oc.split_reply(reply)
    assert abs(len(parts[0]) / rate - 3.0) < 0.01


def test_a_speakers_percentage_is_in_the_computed_length():
    from mathula_tv.dub_workbench import Workbench

    bench = SimpleNamespace(_voice_pace=lambda *a: 0.087, tts=SimpleNamespace(_unit_stretch=lambda group: 1.25))
    bench._speaker_stretch = lambda *a: Workbench._speaker_stretch(bench, *a)
    plain = SimpleNamespace(_voice_pace=lambda *a: 0.087, _speaker_stretch=lambda *a: 1.0)
    text = "Kunenzalo futhi. Yingakho sixhumane ne-DIRCO."
    slowed, own = Workbench._computed_ms(bench, text, "SPEAKER_00", 0, 5000), Workbench._computed_ms(plain, text, "SPEAKER_00", 0, 5000)
    assert slowed > own * 1.15
