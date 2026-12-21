"""A name the job lists with a plain language tag is drawn in that language even when the speaker's audio does not carry it."""
from mathula_tv.omnivoice_tts import OmniVoiceTTSBackend


def _bare():
    tts = OmniVoiceTTSBackend.__new__(OmniVoiceTTSBackend)
    tts.name_languages = {"jaca": "xh", "mckenzie": "en+primed"}
    tts.name_language_default = "zu"
    return tts


def test_a_listed_name_in_the_text_makes_an_audio_free_primer():
    primer = _bare()._listed_in_text("Sizomemezela u-MMC Coutriers, kanye no-Chief Jaca, ukuthi baphendule.")
    assert primer["names"] == ["jaca"] and primer["snippets"][0][1] is None
    assert _bare().name_language_of(primer) == "xh"


def test_a_primed_name_or_an_unlisted_one_makes_none():
    assert _bare()._listed_in_text("u-McKenzie uthe lokhu.") is None
    assert _bare()._listed_in_text("u-MMC Coutriers uthe lokhu.") is None
