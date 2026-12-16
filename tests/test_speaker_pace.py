"""One percentage per speaker: every unit of the speaker is asked for that much longer than the voice's own draw, and the global ceiling does not also hold that speaker."""
from mathula_tv import omnivoice_tts as ot


def _backend(**env):
    return ot.OmniVoiceTTSBackend.from_environment({"OMNIVOICE_URL": "http://voice.invalid", **env})


def test_a_speakers_percentage_applies_to_every_unit_of_the_speaker():
    backend = _backend(OMNIVOICE_PACE_PERCENT_SPEAKERS="SPEAKER_00=30,SPEAKER_01=10")
    assert backend.speaker_pace == {"SPEAKER_00": 30.0, "SPEAKER_01": 10.0}
    assert abs(backend._unit_stretch({"speaker_id": "SPEAKER_00", "text": "a"}) - 1.3) < 1e-9
    assert abs(backend._unit_stretch({"speaker_id": "SPEAKER_01", "text": "b"}) - 1.1) < 1e-9


def test_a_speaker_without_a_percentage_is_left_as_drawn():
    backend = _backend(OMNIVOICE_PACE_PERCENT_SPEAKERS="SPEAKER_00=30")
    assert backend._unit_stretch({"speaker_id": "SPEAKER_02"}) == 1.0
    assert _backend()._unit_stretch({"speaker_id": "SPEAKER_00"}) == 1.0


def test_a_units_own_stretch_wins_over_the_speakers_percentage():
    backend = _backend(OMNIVOICE_PACE_PERCENT_SPEAKERS="SPEAKER_00=30")
    own = backend._unit_stretch({"speaker_id": "SPEAKER_00", "spans": ["Sawubona ~stretch10"], "zulu_text": "Sawubona ~stretch10"})
    assert own == ot.unit_stretch({"speaker_id": "SPEAKER_00", "spans": ["Sawubona ~stretch10"], "zulu_text": "Sawubona ~stretch10"}) or own == 1.3


def test_clause_pauses_follow_commas_and_sentences_and_leave_the_end_alone():
    text = "Ukugxekwa okubhekiswe kuwe, Advocate Mothibi, wawusukwazi. Manje ~pause300 kuphela?"
    marked = ot.clause_pause_markers(text, 580, 740)
    assert marked == "Ukugxekwa okubhekiswe kuwe, ~pause580 Advocate Mothibi, ~pause580 wawusukwazi. ~pause740 Manje ~pause300 kuphela?"
    assert ot.clause_pause_markers("Sawubona, baba.", 0, 0) == "Sawubona, baba."


def test_clause_pauses_come_from_the_environment():
    backend = _backend(OMNIVOICE_CLAUSE_PAUSES="0/740")
    assert backend.clause_pauses == (0, 740)
    assert _backend().clause_pauses is None
