from mathula_tv.omnivoice_tts import OmniVoiceTTSBackend


def _backend(table=None, default="zu"):
    backend = OmniVoiceTTSBackend.__new__(OmniVoiceTTSBackend)
    backend.name_languages = {k.lower(): v for k, v in (table or {}).items()}
    backend.name_language_default = default
    return backend


def _primer(text):
    return {"names": sorted(text.lower().split()), "snippets": [(text, b"", 0.8)]}


def test_a_name_is_said_in_the_language_the_job_gives_it_the_surname_deciding():
    backend = _backend({"Mxenge": "xh", "Victoria": "en", "Nelson Mandela": "en"})
    assert backend.name_language_of(_primer("Victoria Mxenge")) == "xh"
    assert backend.name_language_of(_primer("Nelson Mandela")) == "en"
    assert backend.name_language_of(_primer("Victoria")) == "en"


def test_a_name_the_job_does_not_list_keeps_the_default():
    assert _backend({"Mxenge": "xh"}, "zu").name_language_of(_primer("Siphe")) == "zu"
    assert _backend({}, "en").name_language_of(_primer("Siphe")) == "en"
    assert _backend().name_language_of({"names": [], "snippets": []}) == "zu"


def test_language_priming_keeps_only_the_names_the_job_lists():
    backend = _backend({"Mxenge": "xh"})
    primer = {"names": ["khoi", "mxenge", "san", "victoria"], "snippets": [("Victoria Mxenge", b"", 1.1), ("Khoi San", b"", 0.5)], "reps": 3, "seconds": 5.0}
    kept = backend._only_listed_names(primer)
    assert [s[0] for s in kept["snippets"]] == ["Victoria Mxenge"] and kept["names"] == ["mxenge", "victoria"] and kept["pool_names"] == kept["names"]
    assert backend._only_listed_names({"names": ["siphe"], "snippets": [("Siphe", b"", 0.6)]}) is None
    assert backend._only_listed_names(None) is None


def test_a_name_listed_as_en_plus_primed_has_the_english_tag_and_the_speakers_own_saying_in_front():
    backend = _backend({"McKenzie": "en+primed", "Griffiths": "en"})
    mck = {"names": ["mckenzie"], "snippets": [("McKenzie", b"", 0.5)]}
    grif = {"names": ["griffiths"], "snippets": [("Griffiths", b"", 0.6)]}
    assert backend.name_language_of(mck) == "en" and backend.name_language_of(grif) == "en"
    backend.name_language = True
    backend.match_primer_syllables = 0.0

    class Bank:
        def primed(self, reference, primer, match):
            return ("primed", primer["names"])

    assert backend._name_ref(Bank(), "plain", grif) == "plain"
    assert backend._name_ref(Bank(), "plain", mck) == ("primed", ["mckenzie"])
    kept = backend._only_listed_names({"names": ["mckenzie"], "snippets": mck["snippets"], "pool": mck["snippets"]})
    assert kept["reps"] == 3
