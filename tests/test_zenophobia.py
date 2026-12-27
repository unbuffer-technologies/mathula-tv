"""The user's rule (2026-12-26): "xenophobia" always reaches the voice as "zenophobia", said with the English tag."""
from mathula_tv import omnivoice_tts as ot
from mathula_tv import spoken_english


def test_xenophobia_is_given_to_the_voice_as_zenophobia_and_keeps_the_english_tag():
    assert ot.respell_words("Kusho ukuthi i-xenophobia, Xenophobia ne-xenophobic.") == "Kusho ukuthi i-zenophobia, Zenophobia ne-zenophobic."
    assert spoken_english.in_text("bathi yi-zenophobia.", spoken_english.global_words()) == ["zenophobia"]
