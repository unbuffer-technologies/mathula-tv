"""Versioned, application-controlled pronunciation dictionaries.

Entries are literal substitutions.  They are never interpreted as XML and
cannot inject SSML; an SSML builder must escape the resulting text later.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import hashlib
import json
import re
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from typing import Any, Callable, Iterable, Mapping

from .tts_ssml import CharacterPart, SSMLPart, TextPart


PRONUNCIATION_DICTIONARY_SCHEMA_VERSION = "pronunciation-dictionary-v1"
PRONUNCIATION_ENTRY_SCHEMA_VERSION = "pronunciation-entry-v1"
ZU_CODE_SWITCH_PRONUNCIATION_VERSION = "mathula-zu-code-switch-v2-coloured-v13.18.20"
ZU_NATIVE_DATE_PRONUNCIATION_VERSION = "mathula-zu-native-calendar-date-v2-loanword-month-v13.19.29"
ZU_NATIVE_YEAR_PRONUNCIATION_VERSION = "mathula-zu-native-year-reading-v3-faif-v13.19.28"
ZU_NATIVE_HONORIFIC_PRONUNCIATION_VERSION = "mathula-zu-native-honorific-flow-v1-v13.18.23"
ZU_CONTEXTUAL_NAME_PREFIX_VERSION = "mathula-zu-contextual-name-prefix-v1-v13.18.42"
ZU_REGION_INITIALISM_PRONUNCIATION_VERSION = "mathula-zu-region-initialism-v1-kzn-v13.18.63"
ZU_ENGLISH_SERVICE_CODE_SWITCH_VERSION = "mathula-zu-english-service-code-switch-v1-v13.19.12"
ZU_ENGLISH_ENTITY_CODE_SWITCH_VERSION = "mathula-zu-english-entity-code-switch-v9-brigitte-v13.19.25"
ZU_WEB_RESEARCHED_ORGANISATION_PRONUNCIATION_VERSION = "mathula-zu-web-researched-entity-pronunciation-v2-v13.19.14"
ZU_PREFIXED_CARDINAL_VERSION = "mathula-zu-prefixed-cardinal-v2-currency-safe-v13.18.62"
ZU_RAND_MILLION_CODE_SWITCH_VERSION = "mathula-zu-rand-million-code-switch-v2-english-money-2026-12-19"
ZU_SPACE_GROUPED_THOUSAND_CODE_SWITCH_VERSION = "mathula-zu-space-grouped-thousand-code-switch-v1"
ZU_GROUPED_AMOUNT_CODE_SWITCH_VERSION = "mathula-zu-grouped-amount-english-v1"
ZU_NATIVE_AMOUNT_VERSION = "mathula-zu-native-rand-amount-v1"
ZU_ENGLISH_REFERENCE_NUMBER_CODE_SWITCH_VERSION = "mathula-zu-english-reference-number-code-switch-v1-v13.19.20"
ZU_VOICE_SPECIFIC_PRONUNCIATION_VERSION = "mathula-zu-voice-specific-pronunciation-v1"
ZU_ENGLISH_ORDINAL_CODE_SWITCH_VERSION = "mathula-zu-english-ordinal-code-switch-v1-2026-10-22"
PRONUNCIATION_KINDS = {
    "personal_name",
    "place_name",
    "organisation_name",
    "initials",
    "acronym",
    "number",
    "date",
    "percentage",
    "currency",
    "english_code_switch",
    "commission_term",
    "politics_term",
    "other",
}
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# isiZulu glues short grammatical prefixes (subject "u-", associative "no-"/"na-",
# locative "ku-"/"e-", possessive/relative "ka-"/"wase-"/"nase-" etc.) directly onto
# a code-switched proper noun with no space -- "uBrown Mogotsi", "kuFadiel Adams",
# "noBrown Mogotsi", "enoFadiel Adams" are all real, ordinary isiZulu, not typos.
# A plain \b-style start boundary rejects every one of these, since the character
# immediately before the match is a word character. Only relax the start boundary
# when the match text itself begins with an uppercase letter (i.e. is genuinely a
# code-switched proper noun, never ordinary lowercase vocabulary), and only for a
# short (<=5 char) glued prefix that itself starts at a real word boundary -- so an
# unrelated, longer isiZulu word can never masquerade as a "prefix" of the noun.
_GLUED_PREFIX_LOOKBEHIND = "|".join(rf"(?<=\b[a-z]{{{n}}})" for n in range(1, 6))

# Reviewed letter-name organisations.  These aliases are deliberately explicit:
# an uppercase token is not sufficient evidence that it should be spelled out
# (for example, SARS is normally pronounced as a word).
_SA_ORGANISATION_INITIALISMS = {
    "ANC": "Ay En See",
    "DA": "Dee Ay",
    # Preserve EFF as a voice-native code-switched token. Do not force English
    # letter names or SSML character spelling into South African language voices.
    "EFF": "EFF",
    "IFP": "Eye Eff Pee",
    "MK": "Em Kay",
    "MKP": "Em Kay Pee",
    "NPA": "En Pee Ay",
    "UDM": "You Dee Em",
}

# Azure's isiZulu voices do not consistently infer alphabet names from an
# uppercase token. Keep the alphabet-to-TTS mapping application-owned, then
# register only terms that have been reviewed as true initialisms. This avoids
# spelling word-acronyms such as SARS or SANRAL letter by letter.
_ZU_AZURE_LETTER_NAMES = {
    "A": "Ey",
    "B": "Bee",
    "C": "See",
    "D": "Dee",
    "E": "Ee",
    "F": "Eff",
    "G": "Gee",
    "H": "Aitch",
    "I": "Eye",
    "J": "Jay",
    "K": "Kay",
    "L": "El",
    "M": "Em",
    "N": "En",
    "O": "Oh",
    "P": "Pee",
    "Q": "Cue",
    "R": "Ar",
    "S": "Ess",
    "T": "Tee",
    "U": "You",
    "V": "Vee",
    "W": "Double-you",
    "X": "Ex",
    "Y": "Why",
    "Z": "Zed",
}


def _spell_zu_initialism(value: str) -> str:
    token = str(value).strip().upper()
    if not token or not token.isalpha():
        raise ValueError("Reviewed isiZulu initialism must contain letters only")
    try:
        return " ".join(_ZU_AZURE_LETTER_NAMES[letter] for letter in token)
    except KeyError as exc:  # defensive guard for future non-Latin entries
        raise ValueError(f"Unsupported isiZulu initialism letter: {exc.args[0]}") from exc


@dataclass(frozen=True)
class _ReviewedAcronymSpec:
    token: str
    kind: str
    tts_text: str | None = None
    aliases: tuple[str, ...] = ()
    character_mode: bool = False

    def resolved_tts_text(self) -> str:
        if self.character_mode:
            return self.token
        if self.tts_text is not None:
            return self.tts_text
        if self.kind == "initials":
            return _spell_zu_initialism(self.token)
        raise ValueError(f"Word acronym {self.token} requires reviewed TTS text")


# Curated for South African news, politics, justice, public services, labour and
# economic reporting. This is a practical high-frequency registry, not a claim
# of an official national usage ranking. Unknown uppercase terms still remain
# unchanged and require explicit review before the application forces a reading.
_ZU_SA_PUBLIC_AFFAIRS_ACRONYMS = (
    _ReviewedAcronymSpec("ANC", "initials", character_mode=True),
    _ReviewedAcronymSpec("DA", "initials"),
    _ReviewedAcronymSpec("EFF", "initials"),
    _ReviewedAcronymSpec("MK", "initials"),
    _ReviewedAcronymSpec("MKP", "initials"),
    _ReviewedAcronymSpec("IFP", "initials"),
    _ReviewedAcronymSpec("UDM", "initials"),
    _ReviewedAcronymSpec("ACDP", "initials"),
    _ReviewedAcronymSpec("ATM", "initials"),
    _ReviewedAcronymSpec("BOSA", "acronym", "Bo-sa"),
    _ReviewedAcronymSpec("COPE", "acronym", "Cope"),
    _ReviewedAcronymSpec("PAC", "initials"),
    _ReviewedAcronymSpec("PA", "initials"),
    _ReviewedAcronymSpec("FF+", "initials", "Eff Eff Plus"),
    _ReviewedAcronymSpec("GOOD", "acronym", "Good"),
    _ReviewedAcronymSpec("NPA", "initials"),
    _ReviewedAcronymSpec("NDPP", "initials"),
    _ReviewedAcronymSpec("DPP", "initials"),
    # Real user-reported production defect (job 8372120960474ef6b1d75af7de51a605):
    # the same real occurrence, glued to the isiZulu "i-"/"I-" prefix twice in
    # one job, sounded inconsistent between the two spots ("two different
    # pronunciations... back to back"). Root cause, confirmed live: the
    # previous hyphenated alias "Ay-dak" produces a double-hyphen sequence
    # once glued ("i-Ay-dak"), which Azure's zu-ZA-ThembaNeural phonemizer
    # rendered differently depending on sentence position. A fused,
    # non-hyphenated alias removes the ambiguity -- calibrated live against
    # both real sentences from this job; the user picked the fused form as
    # sounding consistent in both.
    _ReviewedAcronymSpec("IDAC", "acronym", "Aydak"),
    _ReviewedAcronymSpec("IPID", "acronym", "Ay-pid"),
    _ReviewedAcronymSpec("SAPS", "acronym", "Saps"),
    _ReviewedAcronymSpec("PKTT", "initials"),
    _ReviewedAcronymSpec("SIU", "initials"),
    _ReviewedAcronymSpec("CRTT", "initials"),
    _ReviewedAcronymSpec("SSA", "initials"),
    _ReviewedAcronymSpec("SANDF", "initials"),
    _ReviewedAcronymSpec("DPCI", "initials"),
    _ReviewedAcronymSpec("NATJOINTS", "acronym", "Nat-joints"),
    _ReviewedAcronymSpec("JSC", "initials"),
    _ReviewedAcronymSpec("SCA", "initials"),
    _ReviewedAcronymSpec("OCJ", "initials"),
    _ReviewedAcronymSpec("SAHRC", "initials"),
    _ReviewedAcronymSpec("IEC", "initials"),
    _ReviewedAcronymSpec("ICASA", "acronym", "Eye-casa"),
    _ReviewedAcronymSpec("PANSALB", "acronym", "Pan-salb"),
    _ReviewedAcronymSpec("AGSA", "acronym", "Ag-sa"),
    _ReviewedAcronymSpec("GCIS", "initials"),
    _ReviewedAcronymSpec("DIRCO", "acronym", "Dir-co"),
    _ReviewedAcronymSpec("COGTA", "acronym", "Cog-ta"),
    _ReviewedAcronymSpec("DPME", "initials"),
    _ReviewedAcronymSpec("DPSA", "initials"),
    _ReviewedAcronymSpec("DFFE", "initials"),
    _ReviewedAcronymSpec("DBE", "initials"),
    _ReviewedAcronymSpec("DHET", "initials"),
    _ReviewedAcronymSpec("DHA", "initials"),
    _ReviewedAcronymSpec("DCS", "initials"),
    _ReviewedAcronymSpec("DSD", "initials"),
    _ReviewedAcronymSpec("DTIC", "acronym", "Dee-tick"),
    _ReviewedAcronymSpec("DPWI", "initials"),
    _ReviewedAcronymSpec("DWS", "initials"),
    _ReviewedAcronymSpec("DMPR", "initials"),
    _ReviewedAcronymSpec("DCDT", "initials"),
    _ReviewedAcronymSpec("SARS", "acronym", "Sars"),
    _ReviewedAcronymSpec("SASSA", "acronym", "Sassa"),
    _ReviewedAcronymSpec("UIF", "initials"),
    _ReviewedAcronymSpec("NSFAS", "acronym", "En-sfas"),
    _ReviewedAcronymSpec("PRASA", "acronym", "Pra-sa"),
    _ReviewedAcronymSpec("ACSA", "acronym", "Ack-sa"),
    _ReviewedAcronymSpec("SANRAL", "acronym", "San-ral"),
    _ReviewedAcronymSpec("RAF", "initials"),
    _ReviewedAcronymSpec("RTMC", "initials"),
    _ReviewedAcronymSpec("RTIA", "initials"),
    _ReviewedAcronymSpec("SABC", "initials"),
    _ReviewedAcronymSpec("SENTECH", "acronym", "Sen-tech"),
    _ReviewedAcronymSpec("ESKOM", "acronym", "Es-kom"),
    _ReviewedAcronymSpec("TRANSNET", "acronym", "Trans-net"),
    _ReviewedAcronymSpec("TELKOM", "acronym", "Tel-kom"),
    _ReviewedAcronymSpec("PIC", "initials"),
    _ReviewedAcronymSpec("GEPF", "initials"),
    _ReviewedAcronymSpec("GPAA", "initials"),
    _ReviewedAcronymSpec("IDC", "initials"),
    _ReviewedAcronymSpec("DBSA", "initials"),
    _ReviewedAcronymSpec("NEF", "initials"),
    _ReviewedAcronymSpec("NYDA", "initials"),
    _ReviewedAcronymSpec("SETA", "acronym", "See-ta"),
    _ReviewedAcronymSpec("TVET", "acronym", "Tee-vet"),
    _ReviewedAcronymSpec("SAQA", "acronym", "Sah-kwa"),
    _ReviewedAcronymSpec("COSATU", "acronym", "Co-sa-too"),
    _ReviewedAcronymSpec("NUMSA", "acronym", "Num-sa"),
    _ReviewedAcronymSpec("NEHAWU", "acronym", "Neh-ha-woo"),
    _ReviewedAcronymSpec("SADTU", "acronym", "Sad-too"),
    _ReviewedAcronymSpec("DENOSA", "acronym", "De-no-sa"),
    _ReviewedAcronymSpec("SAMWU", "acronym", "Sam-woo"),
    _ReviewedAcronymSpec("PSA", "initials"),
    _ReviewedAcronymSpec("SACP", "initials"),
    _ReviewedAcronymSpec("SANCO", "acronym", "San-co"),
    _ReviewedAcronymSpec("OUTA", "acronym", "Ow-ta"),
    _ReviewedAcronymSpec("SARB", "initials"),
    _ReviewedAcronymSpec("JSE", "initials"),
    _ReviewedAcronymSpec("GDP", "initials"),
    _ReviewedAcronymSpec("CPI", "initials"),
    _ReviewedAcronymSpec("VAT", "acronym", "Vat"),
    _ReviewedAcronymSpec("PAYE", "acronym", "Pay-ee"),
    _ReviewedAcronymSpec("BEE", "acronym", "Bee"),
    _ReviewedAcronymSpec("B-BBEE", "initials", "Triple Bee Ee Ee", ("BBBEE",)),
    _ReviewedAcronymSpec("NHI", "initials"),
    _ReviewedAcronymSpec("POPIA", "acronym", "Pop-ee-ah"),
    _ReviewedAcronymSpec("PAIA", "acronym", "Pie-ah"),
    _ReviewedAcronymSpec("PFMA", "initials"),
    _ReviewedAcronymSpec("MFMA", "initials"),
)

if len(_ZU_SA_PUBLIC_AFFAIRS_ACRONYMS) != 100:
    raise RuntimeError("The South African public-affairs acronym registry must contain 100 entries")
if len({item.token.casefold() for item in _ZU_SA_PUBLIC_AFFAIRS_ACRONYMS}) != 100:
    raise RuntimeError("The South African public-affairs acronym registry contains duplicates")

def said_as_word_acronyms() -> frozenset[str]:
    """The reviewed acronyms the English speaker says as a word (IDAC "eye-dak", SAPS "saps", SARS): names, not spelled letters.  The OmniVoice voice treats them as names, taken from the speaker's own audio."""
    return frozenset(item.token for item in _ZU_SA_PUBLIC_AFFAIRS_ACRONYMS if item.kind == "acronym")


# Regional abbreviations are kept separate from the fixed 100-term organisation
# registry: KZN names a province, not an organisation.  Azure's isiZulu voice
# has been observed trying to pronounce it as a word, so character-mode is the
# safest hidden TTS representation.
_ZU_REGION_CHARACTER_INITIALISMS = frozenset({"KZN"})
_ZU_CHARACTER_INITIALISMS = (
    frozenset(item.token for item in _ZU_SA_PUBLIC_AFFAIRS_ACRONYMS if item.character_mode)
    | _ZU_REGION_CHARACTER_INITIALISMS
)

# ``SA`` is ambiguous in general (it commonly abbreviates South Africa), so it
# must not be added to the global character-mode registry.  In this reviewed
# organisation name, however, it is explicitly the spoken initials S-A.  Match
# only the token itself so attached isiZulu forms such as ``ye-SA First Forum``
# keep their grammatical prefix outside <say-as>.
_ZU_REVIEWED_CHARACTER_PHRASE_INITIALISMS = re.compile(
    r"(?<!\w)(?P<initialism>SA)(?=\s+First\s+Forum(?!\w))",
    re.IGNORECASE | re.UNICODE,
)

# Anonymous-witness designations are letter names, never isiZulu syllables.
# Keep "Witness" as text and put only the reviewed A--K designation in Azure's
# typed character mode. This prevents B/P, C/Si, G/Ki and I/E identity swaps.
_ZU_REVIEWED_WITNESS_DESIGNATIONS = re.compile(
    r"(?<=\bWitness\s)(?P<initialism>[A-K])(?!\w)",
    re.IGNORECASE | re.UNICODE,
)

# IsiZulu locative and concord prefixes are commonly fused to an abbreviation
# in running text (for example eKZN, aseKZN and baseKZN).  They must remain
# outside <say-as>; only the initialism itself is spelled letter by letter.
_ZU_FUSED_INITIALISM_PREFIXES = (
    "kwase",
    "ngase",
    "base",
    "kase",
    "lase",
    "wase",
    "yase",
    "zase",
    "ase",
    "kwa",
    "nge",
    "e",
    "i",
    "u",
)
_ZU_FUSED_KZN = re.compile(
    rf"(?<!\w)(?:{'|'.join(_ZU_FUSED_INITIALISM_PREFIXES)})"
    r"(?P<token>KZN)(?!\w)",
    re.IGNORECASE | re.UNICODE,
)
_ZU_REVIEWED_CODE_SWITCH_PRONUNCIATIONS = {
    # Contextual forms are explicit because isiZulu prefixes are normally
    # attached in writing, while Azure needs the reviewed name isolated.
    "Tshwane": ("Tšhwane", "place_name", ()),
    "iTshwane": ("i Tšhwane", "place_name", ()),
    "eTshwane": ("e Tšhwane", "place_name", ()),
    "iseTshwane": ("ise Tšhwane", "place_name", ()),
    "London": ("Landen", "place_name", ()),
    "neLondon": ("ne Landen", "place_name", ()),
    "Buffalo City": ("Baffalo Siti", "place_name", ()),
    "baseBuffalo City": ("base Baffalo Siti", "place_name", ()),
    # ThembaNeural renders the English word "Service" as "civic/sewic" in
    # this protected organisation name.  The hidden alias was verified by a
    # zu-ZA Azure STT round-trip as "South African Police Service".
    "South African Police Service": (
        "South African Police Sir-vis",
        "organisation_name",
        (),
    ),
    # Both production voices were tested at Azure rate +5% followed by the
    # renderer's 1.03x atempo stage. en-ZA STT recovered the exact protected
    # identity from this hidden form; "Fierst" instead produced "fiast".
    "SA First Forum": (
        "Ess Ey Ferst Forum",
        "organisation_name",
        (),
    ),
    # Keep the approved English noun visible, but give the standard isiZulu
    # voice the non-rhotic South African-English vowel. In the complete
    # production sentence literal ``Ama-Hawks`` was heard/transcribed as
    # ``Ama-hauks``; the hidden ``Ama-Horks`` surface was recovered as
    # ``Ama-hoks``. This is a TTS-only alias and never changes captions.
    "Hawks": ("Horks", "english_code_switch", ()),
    # Live full-phrase calibration on both Thando and Themba recovered literal
    # ``The Hawks`` exactly with en-ZA STT.  Do not attach an isiZulu ``I-`` in
    # translation and do not rewrite the article as ``Dha``: together those
    # older rules produced the audible failure ``I da Hawks``.
    "The Hawks": ("The Hawks", "organisation_name", ()),
    # Real English institution name embedded in isiZulu (e.g. "...waseBritish
    # Rabanda Justice College usejoyina..."). Unmodified, ThandoNeural's en-ZA
    # STT round-trip recovered a garbled "Chastique Koleke" rather than
    # recognizable English. The hidden alias "Jastis Koleji" was calibrated
    # live (job 33cd7b46...) and recovered a clean, literal "Justice College"
    # on en-ZA STT round-trip. This is a TTS-only alias and never changes
    # captions.
    "Justice College": ("Jastis Koleji", "organisation_name", ()),
    # Real person (a public figure in the news), spelling confirmed unchanged
    # against public reporting (Wikipedia "Brown Mogotsi", News24, Daily
    # Maverick etc.) -- do not alter the visible/spoken name. The web-researched
    # alias "Braun Mogotsi" fixed "Brown" but left the Setswana-origin surname
    # unmodified; user feedback on a real render reported the surname itself
    # still sounding wrong and specifically asked for a "kg"-style articulation
    # ("Mokgotsi", not "Mogotsi"). This hand-curated entry supersedes the
    # web-researched one (matches its canonical text) so both halves apply.
    "Brown Mogotsi": ("Braun Mokgotsi", "personal_name", ()),
    # Real person (an advocate in the news, "Advocate Lee Segeels
    # Ncube"). Unmodified, ThandoNeural read "ge" as an English soft-g/j sound
    # -- real en-ZA STT round-trip on job 33cd7b46... recovered "Lee Segeels"
    # as "Lisa Jills" (user-reported live: "Lee Seegels" heard as "Lee
    # Sejels"). Live calibration testing several respellings found the "gu"
    # digraph (as in "guest"/"guide") is what actually forces a hard-g
    # articulation from this voice's English-loanword phonemizer -- plain
    # "gh"/doubled-"g"/capitalization variants all still recovered a soft
    # consonant. "Seguels" recovered "girls"/"sequels" on repeated real
    # round-trips (hard g, no more soft-g/j), while the plain spelling never
    # did across every variant tried. This is a TTS-only alias and never
    # changes captions.
    "Segeels": ("Seguels", "personal_name", ()),
    # Real person (Andre Lincoln, referred to as "Mr. Lincoln"/"General Lincoln"
    # throughout this transcript). Unmodified, ThembaNeural's real en-ZA STT
    # round-trip recovered bare "Lincoln" as "Lingon" -- the "c" was read as a
    # nasalized "ng", losing the hard "k" sound entirely (user-reported live on
    # job 33cd7b46...). This also broke badly in the glued possessive form used
    # elsewhere in this transcript: raw "endlini kaLincoln" round-tripped as
    # "Engine calling all". Live calibration testing confirmed "Linken" (and
    # "Linkon") both recover a clean "Lincoln" in isolation, in the "General
    # Lincoln"/"Mr. Lincoln" context, AND in the glued "ka-" possessive form --
    # "Linken" gave the cleanest full-context round-trip ("General Lincoln Y."
    # vs. the unmodified "General Ling on"). This is a TTS-only alias and never
    # changes captions.
    "Lincoln": ("Linken", "personal_name", ()),
    # Real person (Brigitte Mabandla, former Minister of Justice; a training
    # college is named after her, "Brigitte Mabandla Justice College" -- job
    # 8372120960474ef6b1d75af7de51a605). Unmodified, ThandoNeural's real en-ZA
    # STT round-trip recovered "Brigitte" as garbled "pregite" (user-reported
    # live: "bridget is not pronounced correctly"). Live calibration testing
    # several respellings found "Bridjit" recovers a clean "Brigitte" on
    # repeated en-ZA STT round-trips (matching the real person's own
    # anglicized "Bridget"-style pronunciation); plain "Bridget" instead
    # recovered as unrelated "project". This is a TTS-only alias and never
    # changes captions.
    "Brigitte": ("Bridjit", "personal_name", ()),
    # The standard zu-ZA voices are not multilingual and Azure does not support
    # <lang xml:lang="en-ZA"> for them. Keep the protected/display spelling,
    # but give the voice a calibrated South African-English approximation instead
    # of letting it infer isiZulu phonetics for the English social descriptor.
    "coloured": ("Khalad", "english_code_switch", ("colored",)),
    # Real person: Godrich Gardee, EFF deputy president and the party's
    # Mbombela mayoral candidate (job fb3d08b63fed4d90922b08f7e325b906,
    # confirmed via web search against en.wikipedia.org/wiki/Godrich_Gardee).
    # CORRECTION, 2026-09-16: this entry previously targeted "Godfrey Gidi"
    # and respelled it "Godrej Gade" -- but "Godfrey Gidi" was never a real
    # name at all. Pass 1's automatic STT-restoration correction had
    # fabricated it from the raw ASR text "Godrej Gade" with zero web
    # verification (automatic_web_search was False for this job), and a
    # SEPARATE later user report ("Godfrey Gidi is also wrong godrich gardee
    # is th correct name") caught the real identity error, not just a
    # pronunciation one. Fixed at the source via a manual Pass-1 correction
    # override, so "Godfrey Gidi" no longer appears in any committed text --
    # this dictionary key is renamed to the real surname to match.
    # Separately, real TTS+STT round-trip testing found the FULL name
    # "Godrich Gardee" already round-trips well unmodified (raw score
    # 0.86-1.0 across both configured voices) -- the first name gives the
    # voice enough context to say the surname correctly. Only the bare
    # surname alone mispronounces badly (raw score 0.5, recovered as
    # "ngokade"/"kade") -- a real, separate risk since this session's
    # last-resort compaction mechanism is willing to drop a first name under
    # timing pressure (confirmed: one real rebuild of this exact job did
    # exactly that). "Gaardee" was the only respelling, out of ~20 tested via
    # real round-trip search, that measurably and consistently improved the
    # bare-surname case on BOTH configured voices at once (0.5 -> 0.667 on
    # each, repeat-verified). This is a TTS-only alias and never changes
    # captions.
    "Gardee": ("Gaardee", "personal_name", ()),
    # Real person (SABC News senior reporter, correctly spelled "Taliesha
    # Naidoo" -- confirmed via real web research, job
    # b15075e7268049b491ee9e2222e5811f's own ASR transcript simplified it to
    # "Talisha"; captions keep the ASR spelling unchanged, only the hidden TTS
    # text is corrected here). User-reported live across FOUR rounds: (1)
    # "we are not pronouncing Taliesha Naidoo correctly", (2) after a fix
    # confirmed via STT round-trip alone ("Talisha Naydoo") -- "the 'o' in
    # Naydoo suppose to be dragged", (3) after a second fix ("Taleesha
    # Nai-dooo", confirmed via STT round-trip + real web research into the
    # surname's standard "NAI-doo" pronunciation) -- "the o is still not
    # dragging", followed by "I need the system to find a way of being able
    # to measure" -- built phoneme_recognizer.py's real per-phone duration
    # measurement (recognize_with_timing/phone_durations_ms) specifically for
    # this. (4) Applied that measurement mechanically -- picked "Taleesha
    # Nai-dooooo" for measuring a 50% longer final vowel (90ms vs. 60ms) at
    # the same phone-identity match quality -- and got real, direct
    # correction: "the drag is worse than no drag". Real, confirmed lesson:
    # raw measured phone duration is NOT a reliable proxy for perceived
    # naturalness -- every text-based elongation attempt tried (extra
    # repeated vowels, hyphens, commas) measured as "more dragged" while
    # sounding WORSE by ear, a consistent pattern across multiple real
    # attempts, not one bad guess. Reverted to round 3's "Taleesha Nai-dooo"
    # -- the last version never reported as sounding wrong, only as not yet
    # dragged enough -- and stopped trying to force further elongation via
    # spelling; genuine prosody control (SSML on this one word, not
    # currently supported by this file's SSML builder) would be the correct
    # tool if more drag is wanted, not another respelling guess. This is a
    # TTS-only alias and never changes captions.
    "Talisha Naidoo": ("Taleesha Nai-dooo", "personal_name", ()),
    # Human-approved by ear (job a537c3077a094523b7c15056ccc556a5, 2026-10-22). Web research respelled the name
    # "Jeyikab Zuma" (IPA /dZeIk@b/) and passed its own TTS+STT round trip, yet a native listener heard "Jakab" -- the
    # same lesson as "Talisha Naidoo" above: a speech-to-text round trip is lenient and cannot judge a respelling.
    # Six takes were played back to back and "Jeykhob" was scored 10/10. This entry is hardcoded so research skips it.
    "Jacob Zuma": ("Jeykhob Zuma", "personal_name", ()),
    # Human-approved by ear (job a537c3077a094523b7c15056ccc556a5, 2026-10-23). Web research respelled it "Em Khey
    # Phaati" (round trip 1.0 against 0.25 for the raw name) but a listener heard "MK part": the voice swallowed the
    # final soft vowel. Of the takes played in the clip's own sentences, "Em Khey Phaathi" was chosen: research's own
    # first syllables ("Em Khey") with the longer ending ("Phaathi") that the voice no longer swallows.
    "MK Party": ("Em Khey Phaathi", "organisation_name", ()),
    # Generic English-origin code-switched word ("i-racism"/"ne-racism"), not a
    # name -- confirmed via real Azure TTS+STT round-trip testing (2026-09-12,
    # job fb3d08b63fed4d90922b08f7e325b906, user-reported live: "second turn
    # does not pronounce racism well"). The raw spelling is kept as the shared
    # default (it already recovers reasonably, 0.833, on zu-ZA-ThembaNeural),
    # but on zu-ZA-ThandoNeural it garbles ("iresism"/"irathism", 0.667) -- a
    # genuinely per-voice defect, not a universal one: see
    # _ZU_VOICE_SPECIFIC_CODE_SWITCH_PRONUNCIATIONS below for the
    # ThandoNeural-only override, which was the confirmed motivating case for
    # adding per-voice branching to PronunciationEntry at all.
    "racism": ("racism", "english_code_switch", ()),
}
# A handful of code-switch pronunciations measurably help on one configured
# Azure zu-ZA voice but measurably HURT on another (confirmed via real TTS+STT
# round-trip testing, not assumed) -- a genuine per-voice trade-off, unlike
# every other entry above which shares one tts_text across every voice. Any
# voice not listed here for a given display_text falls back to that entry's
# ordinary shared tts_text, so adding a voice-specific branch can never affect
# a voice (including any future one added to the roster) it wasn't measured
# against.
_ZU_VOICE_SPECIFIC_CODE_SWITCH_PRONUNCIATIONS: dict[str, dict[str, str]] = {
    "racism": {"zu-ZA-ThandoNeural": "raysizim"},
}
_SUPPORTED_SA_LANGUAGE_LOCALES = {
    "nr-za",  # isiNdebele
    "nso-za",  # Sepedi
    "ss-za",  # siSwati
    "st-za",  # Sesotho
    "tn-za",  # Setswana
    "ts-za",  # Xitsonga
    "ve-za",  # Tshivenda
    "xh-za",  # isiXhosa
    "zu-za",  # isiZulu
}

# Azure's isiZulu voices can split a fused grammatical prefix from an
# abbreviated honorific, then treat the abbreviation's full stop as a sentence
# boundary.  For example, ``noMnu. Adams`` has been heard as ``no`` followed by
# a conspicuous pause.  Expand only the hidden TTS form; the approved translation
# and captions retain their editorial spelling.
_ZU_HONORIFIC_EXPANSIONS = {
    "mnu": "Mnumzana",          # the ear (2026-11-25: "Mnu is not pronounced mnumzana"); "umnumzana" is the commonest form of the word in the spoken corpus (88), and the project's own note says Mnu is short for Mnumzana
    "nkk": "Nkosikazi",
    "nksz": "Nkosazana",
    "dkt": "Dokotela",
}
# The agent often writes the title with no full stop ("sinoDkt Arthur Shopola"): the voice then read the raw abbreviation (human-reported 2026-11-11, "section what").
# Without the full stop the title is taken only when a name with a capital follows, so an ordinary word is never touched.
# A Zulu prefix glued to the title is any lower-case stretch that ends where the title's capital begins ("onguDkt.", "ngoMnu", "sinoDkt"): a fixed list missed "ongu-" and the voice then read the raw "Dkt." as
# "takt" (job 426b4104, heard at 0:42: the title never reached the voice as a word).
ZU_GLUED_PREFIX = r"kwa|ngo|lika|ku|no|ne|na|ka|u|sino|nino|(?-i:[a-z]{1,6})(?=(?-i:[A-Z]))"
_ZU_FUSED_HONORIFIC = re.compile(
    r"(?<!\w)"
    r"(?P<prefix>" + ZU_GLUED_PREFIX + r")?"
    r"(?P<title>Mnu|Nkk|Nksz|Dkt)"
    r"(?:\.(?=\s|$)|(?=\s+(?-i:[A-Z])))",
    re.IGNORECASE | re.UNICODE,
)


def _zulu_native_honorific_tts(match: re.Match[str]) -> str:
    prefix = str(match.group("prefix") or "")
    title = _ZU_HONORIFIC_EXPANSIONS[match.group("title").casefold()]
    return prefix + title


def _zulu_dynamic_honorific_candidates(
    text: str,
    *,
    language: str,
) -> list[tuple[int, int, PronunciationEntry]]:
    if language.casefold() != "zu-za":
        return []
    candidates: list[tuple[int, int, PronunciationEntry]] = []
    for match in _ZU_FUSED_HONORIFIC.finditer(text):
        before = match.group(0)
        after = _zulu_native_honorific_tts(match)
        candidates.append(
            (
                match.start(),
                match.end(),
                PronunciationEntry(
                    display_text=before,
                    spoken_text=before,
                    tts_text=after,
                    language=language,
                    source="application_default",
                    confidence=1.0,
                    kind="other",
                    notes=(
                        "Application-controlled expansion of an isiZulu honorific abbreviation",
                        ZU_NATIVE_HONORIFIC_PRONUNCIATION_VERSION,
                        "Prevents Azure from inserting a false sentence pause after the fused prefix",
                    ),
                ),
            )
        )
    return candidates


def _zulu_dynamic_prefixed_initialism_candidates(
    text: str,
    *,
    language: str,
    reviewed_entry: PronunciationEntry | None = None,
) -> list[tuple[int, int, PronunciationEntry]]:
    """Identify KZN inside a fused isiZulu prefix without consuming the prefix."""

    if language.casefold() != "zu-za":
        return []
    candidates: list[tuple[int, int, PronunciationEntry]] = []
    for match in _ZU_FUSED_KZN.finditer(text):
        before = match.group("token")
        entry = reviewed_entry or PronunciationEntry(
            display_text=before,
            spoken_text=before,
            # Character-mode keeps the literal token in the hidden text;
            # build_initialism_ssml_parts supplies the safe <say-as>.
            tts_text=before.upper(),
            language=language,
            source="application_default",
            confidence=1.0,
            kind="initials",
            notes=(
                "Reviewed KwaZulu-Natal regional initialism",
                ZU_REGION_INITIALISM_PRONUNCIATION_VERSION,
                "Preserves the fused isiZulu prefix outside character spelling",
            ),
        )
        candidates.append(
            (
                match.start("token"),
                match.end("token"),
                entry,
            )
        )
    return candidates


# Government isiZulu uses indigenous month names and a day concord, for
# example ``mhla ziyi-19 kuNcwaba``. Translation models often emit hybrids such
# as ``ngomhla ka-19 Agasti``. Azure's locale-independent SSML date hint is not
# supported for isiZulu, so the hidden TTS layer owns this deterministic
# normalization while the approved/display text remains immutable.
_ZU_CALENDAR_MONTHS = (
    ("Masingana", ("January", "Januwari", "Masingana")),
    ("Nhlolanja", ("February", "Febhuwari", "Nhlolanja")),
    ("Ndasa", ("March", "Mashi", "Ndasa")),
    ("Mbasa", ("April", "Ephreli", "Mbasa")),
    ("Nhlaba", ("May", "Meyi", "Nhlaba")),
    ("Nhlangulana", ("June", "Juni", "Nhlangulana")),
    ("Ntulikazi", ("July", "Julayi", "Ntulikazi")),
    ("Ncwaba", ("August", "Agasti", "Ncwaba")),
    ("Mandulo", ("September", "Septhemba", "Mandulo")),
    ("Mfumfu", ("October", "Okthoba", "Mfumfu")),
    ("Lwezi", ("November", "Novemba", "Lwezi")),
    ("Zibandlela", ("December", "Disemba", "Zibandlela")),
)


def _zulu_month_aliases() -> dict[str, str]:
    result: dict[str, str] = {}
    for canonical, aliases in _ZU_CALENDAR_MONTHS:
        for alias in aliases:
            for value in (
                alias,
                f"ku{alias}",
                f"u{alias}",
                f"ngo{alias}",
                f"ngo-{alias}",
            ):
                result[value.casefold()] = canonical
    return result


_ZU_MONTH_BY_ALIAS = _zulu_month_aliases()


def _zulu_month_loanword_aliases() -> dict[str, str]:
    """Same alias-matching surface as _ZU_MONTH_BY_ALIAS, but mapping to the
    established English-borrowed isiZulu month name (_ZU_CALENDAR_MONTHS'
    aliases[1], e.g. "Novemba") instead of the traditional/canonical name
    (aliases[2]/the tuple's own first element, e.g. "Lwezi").

    Real user feedback, 2026-09-07: "probably only 10% of people who
    understand zulu know what 'lwamhla lu-1 kuLwezi' means, let's only use
    the borrowed english words" -- confirms this session's own earlier,
    separately-established finding that June/August/December/March's
    borrowed forms (Juni/Agasti/Disemba/Mashi) are the real, everyday isiZulu
    vocabulary, not the traditional calendar names. _zulu_native_date_tts
    previously normalized an already-correct loanword month spelling (e.g.
    someone wrote "Mashi") to the obscure traditional name ("Ndasa") in its
    TTS output -- exactly backwards from what real speakers use.
    """
    result: dict[str, str] = {}
    for _canonical, aliases in _ZU_CALENDAR_MONTHS:
        loanword = aliases[1]
        for alias in aliases:
            for prefix in ("", "ku", "u", "ngo", "ngo-"):
                result[f"{prefix}{alias}".casefold()] = loanword
    return result


_ZU_MONTH_LOANWORD_BY_ALIAS = _zulu_month_loanword_aliases()


def _zulu_month_english_code_switch_aliases() -> dict[str, str]:
    """Same alias-matching surface as _ZU_MONTH_BY_ALIAS (every prefix
    variant of every month spelling), but mapping to the REBUILT form with
    the month itself code-switched to plain English -- e.g. "ngoNovemba" ->
    "ngoNovember" -- keeping whatever Zulu grammatical prefix (locative
    "ngo-", associative "ku-"/"u-") was already glued on, since that is
    sentence grammar, not part of the date itself. Real user feedback,
    2026-09-07: "most native speakers in South Africa code switch dates to
    english instead of the native pronunciation" -- confirmed live for the
    "November" case (see _ZU_MONTH_BARE_DAY below); used generally here on
    that direction, not individually re-verified for all 12 months.
    """
    result: dict[str, str] = {}
    for canonical, aliases in _ZU_CALENDAR_MONTHS:
        english_name = aliases[0]
        for alias in aliases:
            for prefix in ("", "ku", "u", "ngo", "ngo-"):
                result[f"{prefix}{alias}".casefold()] = f"{prefix}{english_name}"
    return result


_ZU_MONTH_ENGLISH_CODE_SWITCH_BY_ALIAS = _zulu_month_english_code_switch_aliases()
_ZU_MONTH_PATTERN = "|".join(
    re.escape(value) for value in sorted(_ZU_MONTH_BY_ALIAS, key=lambda item: (-len(item), item))
)
_ZU_CALENDAR_DATE = re.compile(
    # Real production case (job fb3d08b63fed4d90922b08f7e325b906, 2026-09-07):
    # a Zulu class-11 relative concord ("lwa-") glued directly onto "mhla"
    # with no space ("lwamhla lu-1 kuLwezi") -- the plain `(?<!\w)` boundary
    # rejects this outright, since "mhla" doesn't start at a real word
    # boundary. Reuses _GLUED_PREFIX_LOOKBEHIND (already proven for the same
    # shape on code-switched proper nouns and _ZU_MONTH_BARE_DAY) so this
    # falls through to the raw/unhandled bare-digit reading instead of the
    # intended native construction whenever grammar glues a prefix on.
    rf"(?:(?<!\w)|{_GLUED_PREFIX_LOOKBEHIND})"
    rf"(?P<prefix>"
    rf"(?:(?:ngumhla|ngomhla|umhla|mhla)\s+)"
    rf"(?:(?:ka|ziyi|zingama|zi|lu)\s*-?\s*)?"
    rf")?"
    rf"(?P<day>0?[1-9]|[12][0-9]|3[01])"
    rf"(?:st|nd|rd|th)?"
    rf"(?:\s+|\s*[-/.]\s*)"
    rf"(?P<month>{_ZU_MONTH_PATTERN})"
    rf"(?P<year>\s*,?\s*(?:19|20)[0-9]{{2}})?"
    rf"(?!\w)",
    re.IGNORECASE | re.UNICODE,
)

_ZU_DATE_COMPOUND_UNITS = {
    1: "nanye",
    2: "nambili",
    3: "nantathu",
    4: "nane",
    5: "nesihlanu",
    6: "nesithupha",
    7: "nesikhombisa",
    8: "nesishiyagalombili",
    9: "nesishiyagalolunye",
}

# Translation text often preserves an exact numeral after an isiZulu concord,
# for example ``izigidi ezingu-31`` or ``abantu abangu-80``.  Azure's zu-ZA
# voices do not reliably read that mixed written form.  Normalize the hidden
# TTS layer, not the approved/display text.  This first reviewed grammar covers
# 20--99, including the monetary and head-count constructions that exposed the
# defect in job d724a4c9.  Values outside the reviewed range remain untouched
# instead of guessing at noun-class morphology.
_ZU_MONTH_AFTER_FIGURE = (
    r"(?:[a-z]{0,3})?(?-i:Januwari|Februwari|Febhuwari|Mashi|Apreli|Meyi|Juni|Julayi|Agasti|Septhemba|Septemba|Okthoba|Oktoba|Novemba|Disemba|Ndasa|Mbasa|Ncwaba|Mpandula|Mfumfu|Lwezi|Zibandlela|Ntulikazi|"
    r"January|February|March|April|May|June|July|August|September|October|November|December)"
)
# A figure of one to three digits after an isiZulu prefix (three since 2026-11-29: "abangu-119", "abangu-115" reached the voice as digits and came out as a 0.3 s mumble that a listener heard as "95").  The prefix is any vowel-final piece of grammar written before the digits (u-60, ngo-7, no-9%, wama-40, eziyi-8, kwengama-73,
# ezingama-21, eyi-14): the corpus audit (69,875 sentences, 2026-11-10) showed a list of prefixes always lags real usage.  Left to other rules: ordinals ("owesi-10", "lesi-6": ending
# in -si), a day before a month name ("ka-22 Novemba"), a grouped amount (4,500; 10 000) and names that end in a consonant (COVID-19).
_ZU_PREFIXED_TWO_DIGIT_CARDINAL = re.compile(
    r"(?<![\w-])"
    r"(?P<prefix>(?:(?-i:[a-z]{1,10})|(?-i:[A-Z][a-z]{1,3}))(?<=[aeiou])(?<!si)(?<!SI))\s*-\s*"
    r"(?P<number>[1-9][0-9]{0,2})"
    r"(?:\.(?P<decimals>[0-9]{1,3}))?"
    r"(?P<percent>\s?%)?"
    r"(?![0-9A-Za-z])(?!,[0-9])(?![:/][0-9])(?![  ][0-9]{3})(?!\s*" + _ZU_MONTH_AFTER_FIGURE + r")",          # nothing stuck to the figure (so 2024 is not 202 + 4); not a time or a fraction: not an ordinal suffix (4th, 22nd)
    re.IGNORECASE | re.UNICODE,
)
# A bare figure of one or two digits with no Zulu prefix glued before it: "eSection 79", "Act 12", "5 abantu".  Reported 2026-11-11 ("section seventhy nine"): it went to the
# voice as digits.  Left to the other rules: a figure with letters or digits stuck to it (4th, 2026, R50), a decimal or thousands separator inside a bigger number (79.5, 4,500,
# 10 000), a time or a ratio (14:30, 2/3), a range (79-80), and a day before a month name ("22 Novemba": the date rule is longer and wins).
_ZU_BARE_FIGURE = re.compile(
    r"(?<![\w.,:/%$#-])(?<!R\s)(?P<number>[1-9][0-9]?)"
    r"(?:\.(?P<decimals>[0-9]{1,3}))?"
    r"(?P<percent>\s?%)?"
    r"(?![0-9A-Za-z])(?![.,][0-9])(?![:/-][0-9])(?![  ][0-9]{3})(?!\s*" + _ZU_MONTH_AFTER_FIGURE + r")",
    re.UNICODE,
)
_ZU_CARDINAL_TENS = {
    2: "amabili",
    3: "amathathu",
    4: "amane",
    5: "amahlanu",
    6: "ayisithupha",
    7: "ayisikhombisa",
    8: "ayisishiyagalombili",
    9: "ayisishiyagalolunye",
}


_PAUSE_MARKER = re.compile(r"~(?:pause|stretch|compress)\d+")
_ZU_PERCENT_UNIT = " wamaphesenti"


def figure_spelling(number: str, decimals: str = "", percent: bool = False) -> str:
    """The English words, hyphenated, a figure after an isiZulu prefix is said with: "75", "8", % -> "seventy-fayiv-phoynt-eyt wamaphesenti".  What the rules write
    for the listener's list of decimal figures, and what a committed spelling replaces."""
    words = _code_switch_figure_words(int(number))
    if percent and standard_reading("percent"):
        # the plain words: "forty-four point oh five percent" (the Azure-era "phoynt" and the long isiZulu unit "wamaphesenti" are gone)
        return words + ((" point " + " ".join("oh" if d == "0" else _digit_word(d) for d in decimals)) if decimals else "") + " percent"
    if decimals:
        # plain "point" for a voice that reads plain English numbers: the old "phoynt" (spelled for the Azure voice) is read "foint" by OmniVoice (heard: "eight foint one million", job cdcb5e0f 1:31)
        words += ("-point-" if _PLAIN_ENGLISH_NUMBERS.get() else "-phoynt-") + "-".join(_digit_word(d) for d in decimals)
    return words + (_ZU_PERCENT_UNIT if percent else "")


def prefixed_figures(texts: Iterable[str]) -> list[tuple[str, str, bool]]:
    """The figures written after an isiZulu prefix in the texts ("ku-75.8%", "abangu-11"), once each, as (number, decimals, percent): the ones a person may want to say differently."""
    found: dict[str, tuple[str, str, bool]] = {}
    for text in texts:
        times = [(m.start(), m.end()) for m in _time_of_day_matches(text)]          # a time of day is listed as a time (written_times), not as a decimal figure
        for match in [*_ZU_PREFIXED_TWO_DIGIT_CARDINAL.finditer(text), *_ZU_BARE_FIGURE.finditer(_PAUSE_MARKER.sub(" ", text))]:
            if any(start <= match.start() < end for start, end in times) or native_count(match, text):          # a time; a count said as the isiZulu counting word
                continue
            key = match.group("number") + ("." + match.group("decimals") if match.group("decimals") else "") + ("%" if match.group("percent") else "")
            found.setdefault(key, (match.group("number"), match.group("decimals") or "", bool(match.group("percent"))))
    return list(found.values())


def tens_words_used(texts: Iterable[str]) -> list[str]:
    """The tens words (seventy, eighty ...) that the figures in these texts are said with, once each, lowest first: each is one choice for a whole ten."""
    found = {int(number) // 10 for number, _decimals, _percent in prefixed_figures(texts) if int(number) > 31}
    return [_EN_TENS[t] for t in sorted(found)]


def decimal_figures(texts: Iterable[str]) -> list[tuple[str, str, bool]]:
    return [figure for figure in prefixed_figures(texts) if figure[1]]


# a figure or year entry ("11", "31%", "75.8%", "2006") in the dictionary is for the figure and year rules alone: a bare number must not match every "11" or "2006" of a text (a day before a month, an amount, a case number)
_WHOLE_FIGURE_ENTRY = re.compile(r"\d{1,2}%?|(?:19|20)\d{2}")


def _unit_just_said(before: str) -> bool:
    """Did the text just say the isiZulu word for percent before this figure?  "amaphesenti angu-31%" and "ngamaphesenti angaphezu kuka-31%": "...phesenti" within the last
    three words, with no other figure in between (a second figure after "amaphesenti angu-75 kanye" is its own)."""
    found = list(re.finditer(r"phesenti", before, re.IGNORECASE))
    if not found:
        return False
    between = before[found[-1].end():].split()
    return len(between) <= 3 and not any(any(c.isdigit() for c in word) for word in between)


# A COUNT of 2-9 (people, things, years, days): the newspaper writes it as the counting word that agrees with the noun, and people say it that way aloud (Isolezwe 2026-11-27: amabili 4,669, ezimbili 3,174,
# ababili 2,339 against a few digits; 478 h of transcribed speech: two, three, six, seven, eight, nine are isiZulu far more often than English; the listener heard both on OmniVoice and chose the native
# ones).  What marks a count is the prefix written before the digit, and the prefix carries the noun's class: the relative concord of the plural classes is aba- (2), e- (4), a- (6), ezi- (8 and 10), so
# "abangu-5", "engu-6", "angu-4" and the bare concords "aba-3", "emi-2", "ezi-3" are counts.  Times and dates (ngo-, ka-, ku-), years, ordinals and 10 and over keep the English code-switch.
_COUNT_CLASS = {"abangu": "2", "aba": "2", "engu": "4", "emi": "4", "angu": "6", "ezingu": "?", "ezi": "?"}
_COUNTED_NOUN = re.compile(r"^(?:ne|na|nge|nga|nase|nese|kwe|kwa|ku|o|ngo|no|se)?[ie]?zi(?P<nasal>[nm])?[a-z]", re.IGNORECASE)


def _plural_class_of_ezi(text_before: str) -> str | None:
    """Which plural class the counted noun before an "ezi-" count is in: 10 (izin-, izim-: izinsuku, izinto, izingane) or 8 (izi- before anything else: izikhulu, izifundo), looking at the nearest three words."""
    for word in reversed(re.findall(r"[A-Za-z']+", text_before)[-3:]):
        found = _COUNTED_NOUN.match(word)
        if found:
            return "10" if found.group("nasal") else "8"
    return None


def native_count(match: re.Match[str], text: str = "", override: Mapping[str, str] | None = None) -> str | None:
    """The isiZulu counting word (ababili, emihlanu, ezintathu, emiyisithupha) for a count of 2-9 written after its prefix ("abangu-2", "engu-5", "ezingu-3"), else None: the figure is spoken as English as before.
    None for a time, a date, a year, 10 and over, a decimal, a percent, a prefix that is not a count, a noun whose class cannot be told, and a figure the listener spelled by ear (``override``)."""
    number = match.group("number")
    if match.group("decimals") or match.group("percent") or not re.fullmatch(r"[2-9]", number) or (override or {}).get(number):
        return None
    cls = _COUNT_CLASS.get(match.group("prefix").lower())
    if cls == "?":
        cls = _plural_class_of_ezi(text[:match.start()])
    if cls is None:
        return None
    from .zulu_numerals import cardinal

    return cardinal(int(number), cls)


def _zulu_prefixed_two_digit_cardinal(match: re.Match[str], text: str = "", override: Mapping[str, str] | None = None) -> str:
    """A figure (1-99, with decimals and a percent sign) after an isiZulu prefix is code-switched to English number words, the prefix kept ("kuka-31%" ->
    "kuka-thethi-waan wamaphesenti"): the isiZulu numerals take too much room in the window (human decision, 2026-11-10), and the raw digits are read by the voice with
    English sounds of its own ("titty one").  A decimal figure the listener spelled by ear (``override``, keyed "75.8%") is said as spelled.  The unit word is not said twice
    after the isiZulu word for percent ("amaphesenti angu-31%")."""
    native = native_count(match, text, override)
    if native:
        return native
    return f"{match.group('prefix')}-{_figure_words(match, text, override)}"


# An amount of money of three digits ("izigidi ezingama-286 zamarandi", "R286 million") is said in full English, "two hundred and eighty-six": the short counting reading ("two-eighty-six", chosen by ear
# 2026-11-29 for a count of votes, "one-nineteen") is how people say a count, not an amount of money, and the listener heard the money wrong (2026-12-19, job 66b33a83, "286 million rand").
_MONEY_AFTER_FIGURE = re.compile(r"\s*(?:zama|ama)?[Rr]andi\b|\s*(?:million|billion|rand)\b", re.IGNORECASE)
_MONEY_BEFORE_FIGURE = re.compile(r"(?:izigidi|zigidi|ibhiliyoni|amabhiliyoni|amarandi|amaRandi)\s+\S*$|\bR\s?$", re.IGNORECASE)


def _is_money_figure(match: re.Match[str], text: str) -> bool:
    """A whole figure of 100-999 that stands for an amount of rand: the words after it say rand/million/billion, or the words before it say millions/billions/rand."""
    if len(match.group("number")) != 3 or match.group("decimals") or match.group("percent"):
        return False
    return bool(_MONEY_AFTER_FIGURE.match(text, match.end()) or _MONEY_BEFORE_FIGURE.search(text[max(0, match.start() - 40):match.start()]))


def _money_figure_words(value: int) -> str:
    """The English words of an amount of 100-999, hyphen-joined as one figure the renderer spaces for the voice: 286 -> "two-hundred-and-eighty-six" (read "two hundred and eighty-six": the voice
    said the "and" of an amount when it was written, and a listener heard the money wrong without it, job 66b33a83 2026-12-19)."""
    hundreds, rest = divmod(value, 100)
    return f"{_EN_UNITS[hundreds]}-hundred" + (f"-and-{_english_cardinal_word(rest)}" if rest else "")


def _figure_words(match: re.Match[str], text: str, override: Mapping[str, str] | None = None) -> str:
    """The English words of a figure match (number, decimals, percent groups): a person's spelling when the dictionary has one, else the rules'; the unit not said twice."""
    figure = match.group("number") + ("." + match.group("decimals") if match.group("decimals") else "") + ("%" if match.group("percent") else "")
    words = (override or {}).get(figure) or (_money_figure_words(int(match.group("number"))) if _is_money_figure(match, text) else figure_spelling(match.group("number"), match.group("decimals") or "", bool(match.group("percent"))))
    if match.group("percent") and _unit_just_said(text[max(0, match.start() - 80):match.start()]):
        words = re.sub(r"\s+(?:w?amaphesenti|percent)$", "", words, flags=re.IGNORECASE)          # the sentence just said the unit, whoever spelled the figure
    return words


_ZU_CODE_SWITCH_RAND_MILLION = re.compile(
    r"(?<![\w.,])R\s?(?P<number>[1-9][0-9]{0,2})(?:\.(?P<decimals>[0-9]{1,2}))?\s?(?P<unit>million|billion)(?!\w)",
    re.IGNORECASE | re.UNICODE,
)          # "u-R28 million", "ngo-R250 million", "ku-R14.6 million": how Isolezwe writes a rand amount (169 times in its crawl; "izigidi ezingama-28 zamarandi" twice); the prefix stays in front of what the match is replaced by
# Money is said in English (the user, 2026-12-19, after hearing "izigidi ezingama-286 zamarandi" and then the English phrase by ear: "omnivoice can pronounce english"; this replaces the 2026-12-09 choice of a
# long native reading for a written "izigidi ezingu-28 zamaRandi").  Written "izigidi ezingu-28 zamaRandi" (the concord is any: ezi-, ezingu-, ezingama-, eziyi-), with or without the prefix that
# joins "izigidi" ("kwezigidi", "ngezigidi", "nezigidi"), is said "twenty-eight million rand", the prefix kept: "kwe-two hundred and eighty-six million rand".  1 to 999.
_ZU_NATIVE_RAND_MILLION = re.compile(
    r"(?<![\w-])(?:(?P<pre>kwe|nge|ne|ye|we|ze|le)zigidi|izigidi)\s+(?:ezi(?:ngu|ngama|yi)?|ezingama)\s*-\s*(?P<number>[1-9][0-9]{0,2})\s+zama[Rr]andi(?!\w)",
    re.IGNORECASE | re.UNICODE,
)

# Real bug, confirmed live (job b15075e7268049b491ee9e2222e5811f, user-
# reported: "bad pronunciation of 10000"): a South African-formatted amount
# using a SPACE as the thousands separator (e.g. "amaRandi ayi-10 000" for
# R10,000) has no reviewed reading at all -- unlike _ZU_CODE_SWITCH_RAND_
# MILLION above, nothing here ever handled thousands. The leading group
# ("10") is left as a bare digit (read fine by the voice's own native number
# handling), but the trailing "000" group, with a SPACE separating it from
# "10" rather than being part of one attached digit string, independently
# matches _ZU_BARE_REFERENCE_NUMBER's "3+ bare digits" reference-number
# pattern below and gets digit-spelled literally as "zeeroh zeeroh zeeroh"
# instead of being read as a magnitude -- confirmed directly from the real
# SSML sent to Azure: "amaRandi ayi-10 zeeroh zeeroh zeeroh ngemibandela...".
# Fixed per the user's own direction ("we should code switch '10 thousand'",
# "the model should be able to pronounce money like a normal person"): code-
# switch the whole space-grouped amount as English "<N> thousand" rather than
# reading it as isiZulu digits at all -- this is deliberately NOT restricted
# to a currency-word/"R" prefix immediately before it (unlike the million
# case above): an exact "<1-3 digits> 000" shape is essentially always a
# rounded quantity or currency amount in real transcript text, never a
# coincidental reference/docket number (those are not round multiples of
# 1000), so this is safe to apply generally.
_ZU_SPACE_GROUPED_THOUSAND = re.compile(
    r"(?<!\w)(?P<number>[1-9][0-9]{0,2})[  ](?P<thousands>000)(?!\w)",
    re.UNICODE,
)


# Real bug, found by ear (job 13eacc6f9ae64759981ae8910fc28776, "the salary is not pronounced correctly"): a COMMA-grouped
# amount such as "u-4,500" was split at the comma. The leading "4" was left as a bare digit and the trailing "500" matched
# the 3+ bare digits reference-number rule below, so the voice said "four, fayiv zeeroh zeeroh". An amount is one quantity:
# it is read as the English number, the way people code-switch money ("four thousand five hundred rand"). Covers a comma
# group ("4,500", "R19,500", "4,000") and a space group when it carries the R ("R4 500"); a plain space group with 000 is
# the rule above, and anything with a further group (millions) is left alone.
_ZU_GROUPED_AMOUNT = re.compile(
    r"(?<![\d,.])(?P<rand>R\s?)?(?P<lead>[1-9][0-9]{0,2})(?P<sep>,|[  ])?(?P<tail>[0-9]{3})(?![0-9]|,[0-9]{3})",
    re.UNICODE,
)


def _zulu_class10_two_digit_cardinal(number: int) -> str:
    if not 20 <= number <= 99:
        raise ValueError("Reviewed isiZulu monetary cardinal range is 20--99")
    tens, unit = divmod(number, 10)
    value = f"ezingamashumi {_ZU_CARDINAL_TENS[tens]}"
    if unit:
        value += " " + _ZU_DATE_COMPOUND_UNITS[unit]
    return value


_ZU_SMALL_RAND = re.compile(
    r"(?<![\w.,])R\s?(?P<number>[1-9][0-9]{0,2})(?![0-9]|[.,][0-9]|~|\s?(?:million|billion|trillion|thousand|[kmb]n?\b)|[  ][0-9]{3})",
    re.IGNORECASE | re.UNICODE,
)          # "u-R450", "engu-R50": said in English like every other amount, only where the words before talk about money (R21 and R101 are also roads)


def _zulu_dynamic_currency_candidates(
    text: str,
    *,
    language: str,
) -> list[tuple[int, int, PronunciationEntry]]:
    """Rand millions and billions in the hidden TTS layer, two readings and the written form chooses (the user, 2026-12-09: code-switching money compacts speech, native fills a window):
    ``u-R28 million`` (how Isolezwe writes it, 169 times in its crawl) is said as English after its prefix, "u-twenty-eight million rand"; ``izigidi ezingu-28 zamaRandi`` is said in isiZulu,
    "izigidi ezingamashumi amabili nesishiyagalombili zamaRandi", the longer one.  The approved/display text is left untouched.  Thousands (``R4,500``) are not changed here."""

    if language.casefold() != "zu-za":
        return []
    candidates: list[tuple[int, int, PronunciationEntry]] = []
    for match in _ZU_NATIVE_RAND_MILLION.finditer(text):
        number = match.group("number")
        words = _money_figure_words(int(number)) if len(number) == 3 else _english_cardinal_word(int(number))          # "two-hundred-and-eighty-six", "twenty-eight": plain English words, as the voice says an amount
        candidates.append(
            (
                match.start(),
                match.end(),
                PronunciationEntry(
                    display_text=match.group(0),
                    spoken_text=match.group(0),
                    tts_text=(f"{match.group('pre')}-" if match.group("pre") else "") + f"{words} million rand",
                    language=language,
                    source="application_default",
                    confidence=1.0,
                    kind="currency",
                    notes=("Application-controlled English rand-million reading (written as izigidi ezingu-N zamaRandi)", ZU_RAND_MILLION_CODE_SWITCH_VERSION,
                           "Approved/display text remains immutable"),
                ),
            )
        )
    for match in _ZU_CODE_SWITCH_RAND_MILLION.finditer(text):
        before = match.group(0)
        after = f"{_money_figure_words(int(match.group('number'))) if len(match.group('number')) == 3 and not match.group('decimals') else _english_cardinal_word(int(match.group('number'))) if len(match.group('number')) < 3 and not match.group('decimals') else figure_spelling(match.group('number'), match.group('decimals') or '')} {match.group('unit').lower()} rand"          # code-switched English after the Zulu prefix, as the corpus writes it: "u-R28 million" -> "u-twenty-eight million rand"
        candidates.append(
            (
                match.start(),
                match.end(),
                PronunciationEntry(
                    display_text=before,
                    spoken_text=before,
                    tts_text=after,
                    language=language,
                    source="application_default",
                    confidence=1.0,
                    kind="currency",
                    notes=(
                        "Application-controlled English (code-switched) rand-million reading",
                        ZU_RAND_MILLION_CODE_SWITCH_VERSION,
                        "Approved/display code switch remains immutable",
                    ),
                ),
            )
        )
    for match in _ZU_SMALL_RAND.finditer(text):
        if not _money_context(text, match.start()):
            continue
        value = int(match.group("number"))
        candidates.append(
            (
                match.start(),
                match.end(),
                PronunciationEntry(display_text=match.group(0), spoken_text=match.group(0), tts_text=f"{_money_figure_words(value) if value >= 100 else _english_cardinal_word(value)} rand", language=language,
                                   source="application_default", confidence=1.0, kind="currency", notes=("Application-controlled English reading of a small rand amount", "Approved/display digits remain immutable")),
            )
        )
    for match in _ZU_GROUPED_AMOUNT.finditer(text):
        comma = match.group("sep") == ","
        if match.group("sep") is None and not match.group("rand"):
            continue                                            # four to six digits with no mark and no R: a year, a count or a number, not money
        if not comma and not match.group("rand") and match.group("tail") != "000":
            continue                                            # a bare space-grouped number is not necessarily a quantity
        lead, tail = int(match.group("lead")), int(match.group("tail"))
        money = bool(match.group("rand")) or _money_context(text, match.start())          # money is said in English (the user, 2026-12-23: "the zulu model pronounce english money well"); a count that is not money stays native
        start, native = match.start(), (None if money or standard_reading("rand") else _native_amount_words(lead, tail))
        end = match.end()
        if _marked_english(text, end):
            native = None            # the agent asked for the shorter English reading of this figure
            end += len(ZU_ENGLISH_MARKER)
        if native:
            prefix = _COUNT_PREFIX.search(text[max(0, start - 14):start])
            if prefix:            # "abangu-4,500" / "amaRandi ayi-10 000": the concord is part of the reading, no unit noun follows
                start -= len(prefix.group(0))
                after = _with_count_prefix(prefix.group("concord"), native) + (" zamaRandi" if match.group("rand") else "")      # "engu-R2000": the R is the rand, said as the word
            elif match.group("rand") or _money_context(text, match.start()):
                start = _copula_start(text, start)              # "u-4,500": the copula is part of the figure's reading
                after = native + " zamaRandi"
            else:
                after = native
            before = text[start:end]
            notes = ("Application-controlled native isiZulu reading of a grouped number", ZU_NATIVE_AMOUNT_VERSION)
        else:
            before = text[match.start():end]
            after = _grouped_amount_words(lead, tail) + (" rand" if match.group("rand") else "")
            notes = ("Application-controlled English reading of a grouped amount", ZU_GROUPED_AMOUNT_CODE_SWITCH_VERSION)
        candidates.append(
            (
                start,
                end,
                PronunciationEntry(
                    display_text=before,
                    spoken_text=before,
                    tts_text=after,
                    language=language,
                    source="application_default",
                    confidence=1.0,
                    kind="currency",
                    notes=(*notes, "Approved/display digits remain immutable"),
                ),
            )
        )
    return candidates


# Native isiZulu numerals for a rand amount of 1,000 to 99,999. The numeral after "izinkulungwane" (thousands, class 10) takes
# the class 10 concord (ezi-); after "amakhulu" (hundreds, class 6) the class 6 concord (ama-/ayi-). The tens and hundreds
# reuse the reviewed 20--99 tables above. A reading, not a rule of the voice: the person who speaks isiZulu judges it by ear.
_ZU_CLASS10_UNITS = {
    2: "ezimbili", 3: "ezintathu", 4: "ezine", 5: "eziyisihlanu", 6: "eziyisithupha", 7: "eziyisikhombisa",
    8: "eziyisishiyagalombili", 9: "eziyisishiyagalolunye",
}
_ZU_MONEY_WORDS = re.compile(
    r"(khokh|hlawul|mholo|mali\b|marandi|rand|nikez|thol[ae]|phakela|inkokhelo|izindleko|ibhajethi|isabelomali|mkhokho|ntela|nyuswa)",
    re.IGNORECASE,
)
_ZU_COPULA = re.compile(r"(?<![A-Za-z])(?:ngu|u)-$", re.IGNORECASE)


# A count written with a concord ("abangu-4,500", "ezingu-12 000", "amaRandi ayi-10 000") is read as the concord plus the numeral
# noun with its own "yi": abayizinkulungwane ezine namakhulu amahlanu. The concord is the one the translation already chose.
_COUNT_PREFIX = re.compile(r"(?<![A-Za-z])(?P<concord>abangu|ezingu|zingu|engu|ayi)-\s*$", re.IGNORECASE)
_ZU_COUNT_CONCORD_BASE = {"abangu": "aba", "ezingu": "ezi", "zingu": "zi", "engu": "e", "ayi": "a"}


def _with_count_prefix(concord: str, numeral_phrase: str) -> str:
    noun, _, rest = numeral_phrase.partition(" ")
    return _ZU_COUNT_CONCORD_BASE[concord.casefold()] + "yi" + noun[1:] + (" " + rest if rest else "")


_ZU_IDENTIFIER_CONTEXT = re.compile(r"(inombolo|idokethi|docket|case|ID|ifoni|iselula|ireferensi|reference|invoyisi)\W*\w*\W*$", re.IGNORECASE)


def _native_hundreds(value: int) -> str:
    """100--999: 500 -> amakhulu amahlanu, 150 -> ikhulu namashumi amahlanu."""
    hundreds, rest = divmod(value, 100)
    words = "ikhulu" if hundreds == 1 else f"amakhulu {_ZU_CARDINAL_TENS[hundreds]}"
    return words + (" " + _unit_and_tens_words(rest, "na") if rest else "")


# The agent writes a figure with this marker right after it ("u-4,500~en") to have it read in English, which is shorter, when a
# unit does not fit its window with the native isiZulu reading. The marker is never spoken.
ZU_ENGLISH_MARKER = "~en"


def _marked_english(text: str, position: int) -> bool:
    return text[position:position + len(ZU_ENGLISH_MARKER)].casefold() == ZU_ENGLISH_MARKER


def _english_hundreds(value: int) -> str:
    """500 -> "fayiv hundred", 150 -> "wan hundred and fifty": the English reading of a three-digit quantity."""
    hundreds, rest = divmod(value, 100)
    words = f"{_code_switch_number_word(hundreds)} hundred"
    return words + (" and " + (_code_switch_number_word(rest) if rest <= 31 else _english_cardinal_word(rest)) if rest else "")


def _money_context(text: str, position: int) -> bool:
    """Do the words just before a figure talk about paying or money? (4,500 people is a count, not rand.)"""
    return bool(_ZU_MONEY_WORDS.search(text[max(0, position - 45):position]))


def _copula_start(text: str, position: int) -> int:
    found = _ZU_COPULA.search(text[max(0, position - 5):position])
    return position - len(found.group(0)) if found else position


def _unit_and_tens_words(value: int, joiner: str) -> str:
    """1--99 after a joined "na": nanye ... nesishiyagalolunye / neshumi ... / namashumi amabili nanye."""
    tens, unit = divmod(value, 10)
    if tens == 0:
        return _ZU_DATE_COMPOUND_UNITS[unit]
    if tens == 1:
        return "neshumi" + (" " + _ZU_DATE_COMPOUND_UNITS[unit] if unit else "")
    return f"namashumi {_ZU_CARDINAL_TENS[tens]}" + (" " + _ZU_DATE_COMPOUND_UNITS[unit] if unit else "")


def _native_amount_words(lead: int, tail: int) -> str | None:
    """4,500 -> "izinkulungwane ezine namakhulu amahlanu"; 300,000 -> "izinkulungwane ezingamakhulu amathathu"; 250,000 -> "izinkulungwane ezingamakhulu amabili namashumi amahlanu".  None when
    this reading does not cover the amount (more than 999,999).  Money is where a viewer listens hardest, so it is read natively wherever there is a form: the listener judged
    100,000 and 300,000 better said natively than in English (job 33294c3d, 2026-11-14).  The six-figure forms follow the reviewed ones for 20--99 thousand ("ezingamashumi ...")
    with "ezingamakhulu ..." for the hundreds; a speaker judges them by ear."""
    if not 1 <= lead <= 999:
        return None
    if lead >= 100:
        hundreds, rest = divmod(lead, 100)
        thousands = "izinkulungwane eziyikhulu" if hundreds == 1 else f"izinkulungwane ezingamakhulu {_ZU_CARDINAL_TENS[hundreds]}"
        if rest:
            thousands += " " + _unit_and_tens_words(rest, "na")
        words = [thousands]
        h, r = divmod(tail, 100)
        if h == 1:
            words.append("nekhulu")
        elif h:
            words.append(f"namakhulu {_ZU_CARDINAL_TENS[h]}")
        if r:
            words.append(_unit_and_tens_words(r, "na"))
        return " ".join(words)
    if lead == 1:
        thousands = "inkulungwane"
    elif lead < 10:
        thousands = f"izinkulungwane {_ZU_CLASS10_UNITS[lead]}"
    elif lead < 20:
        thousands = "izinkulungwane eziyishumi" + (" " + _ZU_DATE_COMPOUND_UNITS[lead - 10] if lead > 10 else "")
    else:
        tens, unit = divmod(lead, 10)
        thousands = f"izinkulungwane ezingamashumi {_ZU_CARDINAL_TENS[tens]}" + (" " + _ZU_DATE_COMPOUND_UNITS[unit] if unit else "")
    words = [thousands]
    hundreds, rest = divmod(tail, 100)
    if hundreds == 1:
        words.append("nekhulu")
    elif hundreds:
        words.append(f"namakhulu {_ZU_CARDINAL_TENS[hundreds]}")
    if rest:
        words.append(_unit_and_tens_words(rest, "na"))
    return " ".join(words)


def _grouped_amount_words(lead: int, tail: int) -> str:
    """4,500 -> "four thousand fayiv hundred": the English number, spelt so the isiZulu voice says the English words."""
    leading = _code_switch_number_word(lead) if lead <= 31 else _english_cardinal_word(lead)
    words = [f"{leading} thousand"]
    hundreds, rest = divmod(tail, 100)
    if hundreds:
        words.append(f"{_code_switch_number_word(hundreds)} hundred")
    if rest:
        words.append("and " + (_code_switch_number_word(rest) if rest <= 31 else _english_cardinal_word(rest)))
    return " ".join(words)


def _zulu_dynamic_number_candidates(
    text: str,
    *,
    language: str,
    override: Mapping[str, str] | None = None,
) -> list[tuple[int, int, PronunciationEntry]]:
    if language.casefold() != "zu-za":
        return []
    candidates: list[tuple[int, int, PronunciationEntry]] = []
    for match in _ZU_PREFIXED_TWO_DIGIT_CARDINAL.finditer(text):
        before = match.group(0)
        after = _zulu_prefixed_two_digit_cardinal(match, text, override)
        if match.group("percent") and re.match(r"\s+\w", text[match.end():]):
            after += ","          # a percentage is what the viewer must take in: a breath (a comma leaves ~0.15 s) before the next words; no comma where punctuation already follows
        candidates.append(
            (
                match.start(),
                match.end(),
                PronunciationEntry(
                    display_text=before,
                    spoken_text=before,
                    tts_text=after,
                    language=language,
                    source="application_default",
                    confidence=1.0,
                    kind="number",
                    notes=(
                        "Application-controlled isiZulu concorded cardinal reading",
                        ZU_PREFIXED_CARDINAL_VERSION,
                        "Approved/display digits remain immutable",
                    ),
                ),
            )
        )
    taken = [(c[0], c[1]) for c in candidates]
    for match in _ZU_BARE_FIGURE.finditer(text):
        if any(start <= match.start() < end for start, end in taken):
            continue
        before = match.group(0)
        after = _figure_words(match, text, override)
        if match.group("percent") and re.match(r"\s+\w", text[match.end():]):
            after += ","          # the breath after a percentage, as for a prefixed one
        candidates.append(
            (
                match.start(),
                match.end(),
                PronunciationEntry(
                    display_text=before,
                    spoken_text=before,
                    tts_text=after,
                    language=language,
                    source="application_default",
                    confidence=1.0,
                    kind="number",
                    notes=(
                        "Application-controlled English code-switch reading of a bare figure",
                        ZU_PREFIXED_CARDINAL_VERSION,
                        "Approved/display digits remain immutable",
                    ),
                ),
            )
        )
    return candidates


# Digit-by-digit English readings, calibrated by live Azure zu-ZA-ThembaNeural
# synthesis + en-US Azure STT round-trip confidence (the same technique already
# used for _ZU_REVIEWED_CODE_SWITCH_PRONUNCIATIONS above). Real dictionary IPA
# via <phoneme alphabet="ipa"> and <lang xml:lang="en-US"> were both tried first
# and both failed: <lang> is silently ignored by this voice, and <phoneme> IPA
# collapsed to byte-identical output as plain English spelling (this voice
# already applies its own implicit English grapheme-to-phoneme handling to
# embedded Latin-script words, so external phoneme guidance has no effect).
# Real English spelling alone is unreliable per digit ("four" scored 0.71,
# "three" scored 0.05) -- these hand-tuned respellings consistently outperform
# plain spelling. Validated on multiple real multi-digit numbers (STT-recovered
# the exact digit string every time, confidence 0.51-0.78), not just one case.
# The OmniVoice voice reads English: every respelling in this file was chosen against the retired Azure isiZulu voice, whose own G2P garbled the plain word.  Fed to OmniVoice a respelling is just letters,
# and a short last syllable such as "wan" was lost at the end of a dragged-out word (job 498abe36 1:23, "no-twenty-thirty-wan" heard as "twenty thirty").  Inside plain_english_numbers() the number rules write
# the plain English words.  The default (the Azure path) is unchanged.
_PLAIN_ENGLISH_NUMBERS: contextvars.ContextVar[bool] = contextvars.ContextVar("zu_plain_english_numbers", default=False)


@contextlib.contextmanager
def plain_english_numbers():
    token = _PLAIN_ENGLISH_NUMBERS.set(True)
    try:
        yield
    finally:
        _PLAIN_ENGLISH_NUMBERS.reset(token)


# The OmniVoice path (plain_english_numbers) says four kinds of text as standard English where the Azure-era rules gave a long native-isiZulu reading or a respelling (2026-12-18, the listener: the pipeline
# is for OmniVoice first; measured with the voice, the standard reading is shorter by 0.65 s for a percentage, 1.1 s for a rand amount, 1.6 s for a full date and 1.9 s for a phone number in a sentence of ~5 s).
# MATHULA_STANDARD_READINGS lists the classes that are on (default: all four); "off" or "none" restores the old readings; the Azure path never changes.
STANDARD_READING_CLASSES = ("percent", "rand", "date", "phone")


def standard_reading(kind: str) -> bool:
    if not _PLAIN_ENGLISH_NUMBERS.get():
        return False
    chosen = os.environ.get("MATHULA_STANDARD_READINGS")
    if chosen is None:
        return kind in STANDARD_READING_CLASSES
    return kind in {part.strip().lower() for part in chosen.split(",")}


_ZU_ENGLISH_DIGIT_WORDS = {
    "0": "zeeroh",
    "1": "wan",
    "2": "tuu",
    "3": "triiy",
    "4": "four",
    "5": "fayiv",
    "6": "seeks",
    "7": "seven",
    "8": "eyt",
    "9": "nayn",
}
# A reference/identifier number (docket number, case number, phone number) --
# three or more bare digits with no isiZulu grammatical prefix attached and no
# currency marker -- reads as a full isiZulu cardinal-number expansion that can
# take several seconds for a single short number (confirmed real case: a docket
# number transcribed as "3978." measured 4930ms of synthesized audio against a
# 1120ms source window). This does NOT match an isiZulu-prefixed cardinal
# (handled naturally by _ZU_PREFIXED_TWO_DIGIT_CARDINAL above) or a rand amount
# (handled by _ZU_CODE_SWITCH_RAND_MILLION above) -- only a number with no
# surrounding isiZulu grammar, which is the reference/identifier case, not an
# ordinary quantity naturally embedded in isiZulu speech. A year-shaped 4-digit
# token immediately following a month name or a "ka-" year-reference glue is
# claimed first by _zulu_dynamic_date_candidates's month/ka-year mechanism
# (longer, earlier-starting match wins under apply()'s greedy leftmost
# selection) -- this mechanism is deliberately left otherwise unrestricted so
# an unrelated 4-digit reference/docket number (which may coincidentally be
# year-shaped, e.g. "Idokethi 2015") still reads digit-by-digit as before.
_ZU_BARE_REFERENCE_NUMBER = re.compile(
    r"(?<![\w-])(?<!R)(?<!R\s)(?P<number>[0-9]{3,})(?!\w)",
    re.UNICODE,
)


def _zulu_dynamic_reference_number_candidates(
    text: str,
    *,
    language: str,
) -> list[tuple[int, int, PronunciationEntry]]:
    if language.casefold() != "zu-za":
        return []
    candidates: list[tuple[int, int, PronunciationEntry]] = []
    legal = {start for start, _end, _number, _letter in _legal_number_matches(text)}          # the legal class reads these
    for match in _ZU_BARE_REFERENCE_NUMBER.finditer(text):
        if match.start() in legal:
            continue
        before = match.group(0)
        after = " ".join(_digit_word(digit) for digit in before)
        end = match.end()
        if len(before) == 3 and before[0] != "0" and not _ZU_IDENTIFIER_CONTEXT.search(text[max(0, match.start() - 30):match.start()]):
            if _marked_english(text, end):
                after = _english_hundreds(int(before))           # asked for: the shorter English reading
                before, end = text[match.start():end + len(ZU_ENGLISH_MARKER)], end + len(ZU_ENGLISH_MARKER)
            else:
                after = _native_hundreds(int(before))           # a quantity ("abantu abangu-500"), not an identifier
        candidates.append(
            (
                match.start(),
                end,
                PronunciationEntry(
                    display_text=before,
                    spoken_text=before,
                    tts_text=after,
                    language=language,
                    source="application_default",
                    confidence=1.0,
                    kind="english_code_switch",
                    notes=(
                        "Application-controlled English digit-by-digit code switch "
                        "for a reference/identifier number",
                        ZU_ENGLISH_REFERENCE_NUMBER_CODE_SWITCH_VERSION,
                        "Approved/display digits remain immutable",
                    ),
                ),
            )
        )
    return candidates


ZU_LEGAL_NUMBER_VERSION = "mathula-zu-legal-number-digits-v1"
def _digit_word(digit: str) -> str:
    """The word a digit is said with in a digit-by-digit reading: the voice's respelling (Azure), or the plain English word."""
    return _EN_UNITS[int(digit)] if _PLAIN_ENGLISH_NUMBERS.get() else _ZU_ENGLISH_DIGIT_WORDS[digit]


_ZU_LEGAL_ZERO = "ow"             # how a zero is said inside a legal number (the digit table's word; changed here if a listener prefers another)
# A legal number is said one digit at a time, "section two oh four" (human, 2026-11-12: "legal numbers are usually pronounced 1 digit at a time"); the voice said the raw
# digits of "sika-204" as a cardinal, "two hundred and four".  Three or four digits right after a section word ("isigaba 204", "Section 204", "Act 108") or glued to a possessive
# "-ka" after a statement or section word ("ngesitatimende sika-204"), or after a word that NAMES a thing by its number (Bill 204, Room 101, Flight 123, Resolution 1325).  Two-digit
# sections ("Section 79", "seventy-nine") keep the figure rule; a quantity ("abantu 204") has no such word before it and stays a cardinal.
_ZU_LEGAL_CONTEXT = re.compile(r"(?:sigaba|sigabeni|siqephu|sahluko|sitatimende|mthetho|sivumelwano|section|act|clause|regulation|schedule)", re.IGNORECASE)
_ZU_LEGAL_GLUED = re.compile(r"(?<![\w-])(?P<head>[A-Za-z]{0,6}ka)-(?P<number>[1-9][0-9]{2})(?P<letter>[A-Z])?(?![\w])", re.UNICODE)
_ZU_LEGAL_SPACED = re.compile(
    r"(?<!\w)(?P<head>(?:[A-Za-z]{0,8}(?:sigaba|sigabeni|siqephu|sahluko)|(?i:Section|Act|Clause|Regulation|Schedule|Bill|Resolution|Article|Chapter|Paragraph|Rule|Annexure|Case|Room|Flight|Route|Form|Item|Ward|Block|Gate|Platform|Terminal|Bay|Unit))\s+)(?P<number>[1-9][0-9]{2,3})(?P<letter>[A-Z])?(?![\w])(?<!(?:19|20)[0-9]{2})",
    re.UNICODE,
)


def _legal_digit_words(number: str) -> str:
    return "-".join(("oh" if _PLAIN_ENGLISH_NUMBERS.get() else _ZU_LEGAL_ZERO) if digit == "0" else _digit_word(digit) for digit in number)


def _legal_number_matches(text: str) -> list[tuple[int, int, str, str]]:
    """The legal numbers of a text as (start of the number, end, digits, letter): the number alone, not the section word before it (that word keeps its own entry: a job
    lexicon's "Section" outranked a longer span and left "105A" raw, and "Section 204" was read as a quantity)."""
    found: list[tuple[int, int, str, str]] = []
    for match in _ZU_LEGAL_GLUED.finditer(text):
        if _ZU_LEGAL_CONTEXT.search(text[max(0, match.start() - 45):match.start()]) and not _money_context(text, match.start()):
            found.append((match.start("number"), match.end(), match.group("number"), match.group("letter") or ""))
    for match in _ZU_LEGAL_SPACED.finditer(text):
        found.append((match.start("number"), match.end(), match.group("number"), match.group("letter") or ""))
    return found


def _zulu_dynamic_legal_number_candidates(text: str, *, language: str) -> list[tuple[int, int, PronunciationEntry]]:
    if language.casefold() != "zu-za":
        return []
    candidates = []
    for start, end, number, letter in _legal_number_matches(text):          # a section can carry a letter: "105A" is "one oh five A"
        candidates.append((start, end, PronunciationEntry(
            display_text=text[start:end], spoken_text=text[start:end], tts_text=_legal_digit_words(number) + (" " + _ZU_AZURE_LETTER_NAMES[letter] if letter else ""), language=language,
            source="application_default", confidence=1.0, kind="english_code_switch",
            notes=("Application-controlled digit-by-digit reading of a legal number (section two oh four)", ZU_LEGAL_NUMBER_VERSION, "Approved/display digits remain immutable"),
        )))
    return candidates


ZU_PHONE_NUMBER_VERSION = "mathula-zu-phone-number-digits-v1"
# A telephone number written in groups ("082 123 4567", "+27 82 123 4567", "0800 123 456", "011-123-4567") is one number said digit by digit, a short breath between the groups.  The
# middle group of three digits used to be read as a quantity ("one hundred and twenty-three"), and "+27 82" was left to the voice.  It must open with 0 or + and hold 9 to 13 digits
# in all, so a date (02-03-2026), an amount (4 500) and a plain count never match.
_ZU_PHONE_NUMBER = re.compile(
    r"(?<![\w+/.])(?<!\d-)(?P<head>\+\d{1,3}|0\d{1,3})(?P<rest>(?:[  -]\d{2,4}){1,3})(?![\w]|[  -]\d)",
    re.UNICODE,
)


def _zulu_dynamic_phone_number_candidates(text: str, *, language: str) -> list[tuple[int, int, PronunciationEntry]]:
    if language.casefold() != "zu-za":
        return []
    candidates = []
    for match in _ZU_PHONE_NUMBER.finditer(text):
        groups = [match.group("head")] + re.findall(r"\d+", match.group("rest"))
        if not 9 <= sum(len(re.sub(r"\D", "", g)) for g in groups) <= 13:
            continue
        said = []
        for number, group in enumerate(groups):
            digits = " ".join(_digit_word(d) for d in re.sub(r"\D", "", group))
            said.append(("plus " if number == 0 and group.startswith("+") else "") + digits)
        candidates.append((match.start(), match.end(), PronunciationEntry(
            display_text=match.group(0), spoken_text=match.group(0), tts_text=", ".join(said), language=language,
            source="application_default", confidence=1.0, kind="english_code_switch",
            notes=("Application-controlled digit-by-digit reading of a telephone number, a breath between the groups", ZU_PHONE_NUMBER_VERSION, "Approved/display digits remain immutable"),
        )))
    return candidates


ZU_TIME_VERSION = "mathula-zu-time-of-day-v1"
# A time of day written with a point or a colon after an isiZulu prefix ("ngo-9.30", "ngo-14:30") is said as a time, "nine thirty" (human, 2026-11-12: "9.30 looks like the time, not a decimal
# number"); the figure rule read it as a decimal ("nine point three zero").  It is a time only with evidence: the prefix of "at / about" (ngo-, nga-, ka-, ku-) or a time word within the
# sentence (am, pm, o'clock, ekuseni, ntambama ...), minutes 00-59 in two digits, hours 1-23, no percent sign and no quantity word after it ("ngo-9.30 million" stays a decimal).
# The hour and minutes are the same English figure words the figure rule uses; a minute under ten is "ow" and the digit ("nine ow-fayiv"), 00 is just the hour.  A person's spelling
# of the written time ("9.30", the key the figure list shows) replaces the whole reading.
_ZU_TIME_OF_DAY = re.compile(
    r"(?<![\w-])(?P<prefix>(?-i:[a-z]{1,10})(?<=[aeiou]))\s*-\s*(?P<hour>[1-9]|1[0-9]|2[0-3])[.:](?P<minute>[0-5][0-9])"
    r"(?![0-9A-Za-z%])(?!,[0-9])(?!\s*(?:million|billion|trillion|ayizigidi|izigidi|ibhiliyoni|amabhiliyoni|amaphesenti|per))",
    re.IGNORECASE | re.UNICODE,
)
_ZU_TIME_PREFIXES = frozenset({"ngo", "nga", "ka", "ku", "kwa", "kuze"})
_ZU_TIME_WORD = re.compile(r"(?<![A-Za-z])(?:a\.?m\.?|p\.?m\.?|o'clock|ekuseni|ntambama|ebusuku|emini|ngehora|ihora|amahora|ngentsimbi|ntathu)(?![A-Za-z])", re.IGNORECASE)


def time_of_day_words(hour: int, minute: int) -> str:
    """The English words a time is said with after its prefix: 9.30 -> "nayn thethi", 9.05 -> "nayn ow-fayiv", 14.00 -> "two"."""
    said = _code_switch_figure_words(hour)
    if minute:
        said += " " + (f"{'oh' if _PLAIN_ENGLISH_NUMBERS.get() else _ZU_LEGAL_ZERO}-{_digit_word(str(minute))}" if minute < 10 else _code_switch_figure_words(minute))
    return said


def _time_of_day_matches(text: str) -> list[re.Match[str]]:
    found = []
    for match in _ZU_TIME_OF_DAY.finditer(text):
        around = text[max(0, match.start() - 70):match.end() + 70]
        if ":" in match.group(0) or match.group("prefix").casefold() in _ZU_TIME_PREFIXES or _ZU_TIME_WORD.search(around):          # a colon is a time ("ngabo-5:00") on its own
            found.append(match)
    return found


def _zulu_dynamic_time_candidates(text: str, *, language: str, override: Mapping[str, str] | None = None) -> list[tuple[int, int, PronunciationEntry]]:
    if language.casefold() != "zu-za":
        return []
    candidates = []
    for match in _time_of_day_matches(text):
        hour, minute = int(match.group("hour")), int(match.group("minute"))
        written = f"{hour}.{match.group('minute')}"
        words = (override or {}).get(written) or time_spelling(hour, minute)
        candidates.append((match.start(), match.end(), PronunciationEntry(
            display_text=match.group(0), spoken_text=match.group(0), tts_text=f"{match.group('prefix')}-{words}", language=language,
            source="application_default", confidence=1.0, kind="english_code_switch",
            notes=("Application-controlled time-of-day reading (nine thirty), not a decimal figure", ZU_TIME_VERSION, "Approved/display digits remain immutable"),
        )))
    return candidates


def time_spelling(hour: int, minute: int) -> str:
    """The words a written time is said with, a 24-hour time on the clock face: 14.30 -> "tuu thethi"."""
    return time_of_day_words(hour - 12 if hour > 12 else hour, minute)


def written_times(texts: Iterable[str]) -> list[tuple[str, str]]:
    """The times the rules read in these texts (``ngo-9.30``, ``ngabo-5:00``), once each, as (the written time with a point, its words): the ones a person may want to say differently."""
    found: dict[str, str] = {}
    for text in texts:
        for match in _time_of_day_matches(text):
            hour, minute = int(match.group("hour")), int(match.group("minute"))
            found.setdefault(f"{hour}.{match.group('minute')}", time_spelling(hour, minute))
    return list(found.items())


def _without_times(text: str, candidates: Iterable[tuple[int, int, "PronunciationEntry"]]) -> list[tuple[int, int, "PronunciationEntry"]]:
    """The figure rule's candidates minus the ones that sit on a time of day (the time class reads those)."""
    times = [(m.start(), m.end()) for m in _time_of_day_matches(text)]
    return [c for c in candidates if not any(start <= c[0] < end for start, end in times)]


# An ordinal written as an isiZulu concord glued to digits ("owesi-10", "ngowesi-7") is spoken the way people
# code-switch from English into isiZulu: the isiZulu prefix followed by the ENGLISH number word ("owesi-ten").
# Human-approved by ear (job a537c3077a094523b7c15056ccc556a5, 2026-10-22: "that's how people code switch"):
# of four candidate readings -- raw digits, isiZulu number words, English number words, English ordinals -- the English
# number words won. Left to itself the voice reads the raw digits unpredictably. The English word is plain spelling:
# this voice applies its own English handling to Latin-script words, and <lang>/<phoneme> tags are ignored (see the
# digit-by-digit notes above). Display text and the numeric-literal guard keep the digits.
_ZU_ORDINAL_DIGITS = re.compile(
    r"(?<![\w-])(?P<prefix>(?:ng|ka|na|ne|no|k)?o?(?:w|l|s|y|kw|lw)esi)\s*-\s*(?P<number>[0-9]{1,3})(?!\w)",
    re.IGNORECASE | re.UNICODE,
)
_ZU_ORDINAL_SUFFIXED = re.compile(r"(?<![A-Za-z0-9])(?P<number>[1-9][0-9]?)(?:st|nd|rd|th)(?![A-Za-z0-9])", re.UNICODE)          # the number and its suffix only: the prefix stays outside, as in a job lexicon entry
_EN_UNITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
             "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
_EN_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}


def _english_cardinal_word(value: int) -> str:
    if value < 20:
        return _EN_UNITS[value]
    if value < 100:
        tens, unit = divmod(value, 10)
        return _EN_TENS[tens] + (f"-{_EN_UNITS[unit]}" if unit else "")
    hundreds, rest = divmod(value, 100)
    return f"{_EN_UNITS[hundreds]} hundred" + (f" and {_english_cardinal_word(rest)}" if rest else "")


# How the isiZulu voice must be fed the English number words 1-31 so they are heard as those words. Human-approved by
# ear (job a537c3077a094523b7c15056ccc556a5, 2026-10-23): the plain spellings below were played against these respellings
# and the respellings were chosen. They were found by looping candidates through TTS and the English recogniser
# (pronunciation_probe.py) and then confirmed by a native listener; the recogniser alone is not enough. Numbers not
# listed (3, 4, 7, 10-12, 14-17, 20, 22-25, 27 and everything above 31) keep the plain English word.
_ZU_CODE_SWITCH_NUMBER_RESPELLINGS = {
    1: "wan", 2: "tuu", 5: "fayiv", 6: "seeks", 8: "eyt", 9: "nayn", 13: "thurteen", 18: "eyteen", 19: "naynteen",
    21: "twenty-wan", 26: "twenty-seeks", 28: "twenty-eyt", 29: "twenty-nayn", 30: "thethi", 31: "thethi-waan",
}


def _code_switch_number_word(value: int) -> str:
    """The text that makes the isiZulu voice say the English number ``value``, for an ordinal or a day of the month."""
    if _PLAIN_ENGLISH_NUMBERS.get():
        return _english_cardinal_word(value)
    return _ZU_CODE_SWITCH_NUMBER_RESPELLINGS.get(value) or _english_cardinal_word(value)


# The tens words (thirty ... ninety) of a figure above 31 are English words the Zulu voice reads with an accent ("seventhy"); only 30 had a spelling chosen by ear.  A person can spell each
# once ("seventy" -> what the voice should be given) and it applies to every figure in that ten (71, 72 ... 79).  The key is the plain English word; the default is the word itself
# ("thirty" -> "thethi", the 30/31 spelling the ear chose).
TENS_WORDS = tuple(_EN_TENS[t] for t in range(3, 10))
_TENS_OVERRIDE: contextvars.ContextVar[Mapping[str, str]] = contextvars.ContextVar("zu_tens_override", default={})


def tens_word(tens: int) -> str:
    """The word said for the tens digit of a figure 32-99: a person's spelling when the dictionary has one, else the rules' (thirty -> thethi, the others as written)."""
    plain = _EN_TENS[tens]
    return _TENS_OVERRIDE.get().get(plain) or ("thethi" if tens == 3 and not _PLAIN_ENGLISH_NUMBERS.get() else plain)


def _three_digit_figure_words(value: int) -> str:
    """The English words for a figure of 100-999 as people say a count aloud, plain words hyphenated into one: 119 -> "one-nineteen", 115 -> "one-fifteen", 108 -> "one-oh-eight",
    270 -> "two-seventy", 300 -> "three-hundred".  Chosen by ear (2026-11-29, the reporter's "119 ... 115"): as digits the voice said each in 0.3 s; "one hundred nineteen" took 1.2-1.6 s,
    "one nineteen" 1.0-1.2 s, close to the speaker's own 0.56 s."""
    hundreds, rest = divmod(value, 100)
    head = _EN_UNITS[hundreds]
    if rest == 0:
        return f"{head}-hundred"
    if rest < 10:
        return f"{head}-oh-{_EN_UNITS[rest]}"
    return f"{head}-{_english_cardinal_word(rest)}"


def _code_switch_figure_words(value: int) -> str:
    """The English number words for a figure 1-999 in the respellings the ear chose, hyphenated so they are one word: 31 -> "thethi-waan", 75 -> "seventy-fayiv", 44 -> "forty-four", 119 -> "one-nineteen"."""
    if value >= 100:
        return _three_digit_figure_words(value)
    if value <= 31:
        return _code_switch_number_word(value)
    tens, unit = divmod(value, 10)
    head = tens_word(tens)
    return head + ("-" + (_EN_UNITS[unit] if _PLAIN_ENGLISH_NUMBERS.get() else _ZU_CODE_SWITCH_NUMBER_RESPELLINGS.get(unit) or _EN_UNITS[unit]) if unit else "")          # one number is one word to the voice: no pause inside it


_NAME_JOIN_KINDS = frozenset({"english_code_switch", "personal_name", "organisation_name", "place_name", "initials", "acronym"})


def _one_name(previous: tuple[int, int, "PronunciationEntry"], current: tuple[int, int, "PronunciationEntry"], text: str) -> bool:
    """Are these two substitutions neighbouring words of one English name or term ("North" "West", "Crime" "Intelligence", "panic" "attack")?  Both are English words or names
    the dictionary respells, with exactly one space between them: two English words side by side in a Zulu sentence are one English compound, capital or not.  Spacing inside
    such a term made the voice treat each word as its own phrase (human-reported 2026-11-11: "eNorth West University is not hyphenated so it's not flowing"; 2026-11-12:
    "crime intelligence is 2 english words so compounds like that should automatically be hyphened")."""
    (p_start, p_end, p_entry), (c_start, c_end, c_entry) = previous, current
    return (p_entry.kind in _NAME_JOIN_KINDS and c_entry.kind in _NAME_JOIN_KINDS and text[p_end:c_start] == " "
            and not re.search(r"\d", text[p_start:p_end] + text[c_start:c_end]))          # words, not figures: "lesi-6 nowesi-10" are two ordinals, not one term


# A respelled name that ends in a vowel, followed directly by an isiZulu word that begins with the same vowel
# ("Em Khey Phaathi ishintshe"), is read with the two vowels fused into one -- "MK Party" came out as "MK part" -- because
# nothing separates them. Human-diagnosed and human-approved by ear (job a537c3077a094523b7c15056ccc556a5, 2026-10-23):
# a comma after the name (an 80 ms or 150 ms break and a dash were also played; the comma was chosen). Only entity-like
# substitutions are separated, so number words and acronym letters are never touched.
_HIATUS_SEPARATED_KINDS = frozenset({"personal_name", "organisation_name", "place_name", "english_code_switch"})
_NEXT_WORD_INITIAL_VOWEL = re.compile(r"\s+([aeiou])", re.IGNORECASE)


def _name_vowel_hiatus_separator(applied_tts_text: str, kind: str, following_text: str) -> str:
    """A comma when ``applied_tts_text`` ends in the vowel that the next word starts with, else nothing."""
    if kind not in _HIATUS_SEPARATED_KINDS or not applied_tts_text:
        return ""
    last = applied_tts_text[-1].casefold()
    match = _NEXT_WORD_INITIAL_VOWEL.match(following_text)
    return "," if match and last in "aeiou" and match.group(1).casefold() == last else ""


def _zulu_dynamic_ordinal_candidates(
    text: str,
    *,
    language: str,
) -> list[tuple[int, int, PronunciationEntry]]:
    if language.casefold() != "zu-za":
        return []
    candidates: list[tuple[int, int, PronunciationEntry]] = []
    for match in _ZU_ORDINAL_SUFFIXED.finditer(text):
        # "ngo-4th", "22nd", "1st" on their own: a job's lexicon lists these ordinals and a person's spelling of one wins (an entry at the same start sorts first); without it the
        # day is said as the English number word after its prefix, like a day before a month, never as digits.
        number = int(match.group("number"))
        before = match.group(0)
        candidates.append((match.start(), match.end(), PronunciationEntry(
            display_text=before, spoken_text=before, tts_text=_code_switch_number_word(number), language=language, source="application_default",
            confidence=1.0, kind="number",
            notes=("Application-controlled English code switch of an ordinal written with its suffix", ZU_ENGLISH_ORDINAL_CODE_SWITCH_VERSION, "Approved/display digits remain immutable"))))
    for match in _ZU_ORDINAL_DIGITS.finditer(text):
        before = match.group(0)
        after = f"{match.group('prefix')}-{_code_switch_number_word(int(match.group('number')))}"
        candidates.append(
            (
                match.start(),
                match.end(),
                PronunciationEntry(
                    display_text=before,
                    spoken_text=before,
                    tts_text=after,
                    language=language,
                    source="application_default",
                    confidence=1.0,
                    kind="english_code_switch",
                    notes=(
                        "Application-controlled isiZulu-prefixed English ordinal code switch",
                        ZU_ENGLISH_ORDINAL_CODE_SWITCH_VERSION,
                        "Approved/display digits remain immutable",
                    ),
                ),
            )
        )
    return candidates


def _zulu_date_subject_day(day: int) -> str:
    """Return the fully inflected day after ``mhla`` for days 1 through 31."""

    if day == 1:
        return "lulunye"
    if day == 2:
        return "zimbili"
    if day == 3:
        return "zintathu"
    if day == 4:
        return "zine"
    if day == 5:
        return "zinhlanu"
    if 6 <= day <= 9:
        return "ziyi" + _ZU_DATE_COMPOUND_UNITS[day].removeprefix("ne")
    if day == 10:
        return "ziyishumi"
    if 11 <= day <= 19:
        return "ziyishumi " + _ZU_DATE_COMPOUND_UNITS[day - 10]
    tens, unit = divmod(day, 10)
    tens_word = {2: "amabili", 3: "amathathu"}[tens]
    value = f"zingamashumi {tens_word}"
    if unit:
        value += " " + _ZU_DATE_COMPOUND_UNITS[unit]
    return value


def _zulu_date_ordinal_day(day: int) -> str:
    """Return a day modifying the noun ``umhla`` for days 1 through 31."""

    first_nine = {
        1: "wokuqala",
        2: "wesibili",
        3: "wesithathu",
        4: "wesine",
        5: "wesihlanu",
        6: "wesithupha",
        7: "wesikhombisa",
        8: "wesishiyagalombili",
        9: "wesishiyagalolunye",
    }
    if day in first_nine:
        return first_nine[day]
    if day == 10:
        return "weshumi"
    if 11 <= day <= 19:
        return "weshumi " + _ZU_DATE_COMPOUND_UNITS[day - 10]
    tens, unit = divmod(day, 10)
    tens_word = {2: "amabili", 3: "amathathu"}[tens]
    value = f"wamashumi {tens_word}"
    if unit:
        value += " " + _ZU_DATE_COMPOUND_UNITS[unit]
    return value


# Real user-reported production defect (job 8372120960474ef6b1d75af7de51a605):
# a bare 4-digit year embedded in isiZulu speech ("ngoDisemba 2024", "uDisemba
# ka-2024") was NOT being read as a year at all. _ZU_CALENDAR_DATE requires a
# day-of-month digit to match, so a "Month YYYY" or Zulu-possessive "ka-YYYY"
# form (both real, common ways of referring to a year with no day attached)
# fell through entirely -- either caught by the unrelated bare-reference-number
# mechanism (digit-by-digit English, "two zero two four") when space-separated,
# or, when hyphen-glued ("ka-2024"), excluded from THAT mechanism too and left
# to Azure's own raw locale-default number reading, which the user correctly
# described as sounding like "an amount" rather than a date. English speakers
# read a year as two two-digit groups ("twenty twenty-four"), not digit-by-
# digit and not a full cardinal quantity -- calibrated live via real Azure
# zu-ZA-ThandoNeural synthesis + en-ZA STT round-trip (both plain English
# spelling and a phonetic respelling recovered the digits "2024" cleanly; the
# user picked plain spelling by ear as sounding the most natural).
#
# Deliberately scoped to a year with real date-context evidence immediately
# next to it (a month name, or the "ka-" year-reference glue) rather than ANY
# bare 4-digit 19xx/20xx-shaped token -- a first, broader attempt at this fix
# was caught by the existing test suite regressing a real, different case: a
# genuinely unrelated reference/docket number that happens to be year-shaped
# ("Idokethi 2015" -- a docket number, not a year) must keep its established
# digit-by-digit reading, since there is no month/"ka-" context to distinguish
# it from an actual year.
# Real user-reported production defect (job 8372120960474ef6b1d75af7de51a605,
# "twenty-five" heard as clearly Zulu-accented, unlike its sibling
# "twenty-four" which already sounds like natural English): plain "five" has
# no English-multilingual voice to fall back on here (see the "coloured"
# entry's comment above -- these zu-ZA voices are not multilingual at all),
# so this locale's own G2P applies full isiZulu vowel realization to the
# trailing "-ve", instead of the single-syllable English /faɪv/. Live
# calibration (six respellings synthesized and sent for a real listen, since
# Azure STT round-trips every candidate to the correct digit regardless and
# cannot distinguish accent quality) confirmed "faif" recovers a natural
# English "five" ("fayf" also worked equally well; "faif" was kept as the
# more standard-looking English digraph).
#
# Real user-reported production defect (job fb3d08b63fed4d90922b08f7e325b906,
# 2026-09-07): "1" was ALSO still broken, discovered while diagnosing a
# separate "November 1" bare-day-number defect (see _ZU_MONTH_BARE_DAY
# below) -- plain "1" and spelled-out "one" both round-tripped via real
# Azure STT as "ON", not "1"/"one". Confirms this exact mechanism's "1"
# entry was never actually fixed alongside "5" -- it silently affects every
# year ending in 1 too (2001/2011/2021/2031), not just this one bare-day
# case. "wani" round-tripped cleanly as "1" on the same real voice.
_ZU_YEAR_ONES = {
    1: "wan", 2: "two", 3: "three", 4: "four", 5: "faif",
    6: "six", 7: "seven", 8: "eight", 9: "nine",
}
def _year_ones_word(value: int) -> str:
    return _EN_UNITS[value] if _PLAIN_ENGLISH_NUMBERS.get() else _ZU_YEAR_ONES[value]


_ZU_YEAR_TEENS = {
    10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen",
    15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen", 19: "nineteen",
}
_ZU_YEAR_TENS = {
    2: "twenty", 3: "thirty", 4: "forty", 5: "fifty",
    6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety",
}


def _zulu_two_digit_year_words(value: int) -> str:
    """Render 0-99 the way an English speaker reads a year's last two digits
    ("05" -> "oh five", "24" -> "twenty-four", "00" -> "hundred")."""
    if value == 0:
        return "hundred"
    if value < 10:
        return f"oh-{_year_ones_word(value)}"
    if value < 20:
        return _ZU_YEAR_TEENS[value]
    tens, ones = divmod(value, 10)
    word = _ZU_YEAR_TENS[tens]
    if ones:
        word += f"-{_year_ones_word(ones)}"
    return word


_YEAR_OVERRIDE: contextvars.ContextVar[Mapping[str, str]] = contextvars.ContextVar("zu_year_override", default={})


def year_spelling(year: int) -> str:
    """Render a 1900-2099 year as two spoken two-digit groups, e.g. 2024 ->
    "twenty twenty-four", matching how South African English broadcast speech
    actually reads a year -- never digit-by-digit, never a bare cardinal.  What the rules write; a person's spelling replaces it (``_zulu_year_tts``)."""
    head, tail = divmod(year, 100)
    head_word = {19: "nineteen", 20: "twenty"}[head]
    return f"{head_word}-{_zulu_two_digit_year_words(tail)}"          # one year is one word to the voice


def _zulu_year_tts(year: int) -> str:
    """The year as it is said: the spelling a person chose by ear for this year ("2006") when the dictionary has one, else the rules'."""
    return _YEAR_OVERRIDE.get().get(str(year)) or year_spelling(year)


def written_years(texts: Iterable[str]) -> list[int]:
    """The years the rules read in these texts (after a prefix, after a month, or in a full date), once each, in order: the ones a person may want to say differently."""
    found: dict[int, None] = {}
    for text in texts:
        spots = [(m.start(), m.group("year")) for m in _ZU_KA_YEAR.finditer(text)]
        spots += [(m.start("year"), m.group("year")) for pattern in (_ZU_MONTH_YEAR_ONLY, _ZU_CALENDAR_DATE) for m in pattern.finditer(text) if m.group("year")]
        for _, raw in sorted(spots):
            digits = re.search(r"(?:19|20)[0-9]{2}", raw)
            if digits:
                found.setdefault(int(digits.group()), None)
    return list(found)


def _zulu_native_date_tts(match: re.Match[str]) -> str:
    day = int(match.group("day"))
    month = _ZU_MONTH_LOANWORD_BY_ALIAS[match.group("month").casefold()]
    prefix = str(match.group("prefix") or "").strip().casefold()
    year = str(match.group("year") or "")
    if standard_reading("date"):
        # standard English after the isiZulu "ngo-" (as a date with no isiZulu construction is already said): "ngomhla ka-19 Agasti 2026" -> "ngo-nineteen August twenty-twenty-six"
        english_month = _ZU_MONTH_ENGLISH_CODE_SWITCH_BY_ALIAS.get(match.group("month").casefold(), match.group("month"))
        date = ("ngo-" if prefix.startswith(("ngomhla", "ngumhla")) else "") + f"{_code_switch_number_word(day)} {english_month}"
    elif prefix.startswith("ngumhla"):
        date = f"ngumhla {_zulu_date_ordinal_day(day)} ku{month}"
    elif prefix.startswith("umhla"):
        date = f"umhla {_zulu_date_ordinal_day(day)} ku{month}"
    elif not prefix:
        # A day-first date with no isiZulu date construction ("ngo-22 October 2026", "19 August"): human-approved by ear
        # (job a537c3077a094523b7c15056ccc556a5, 2026-10-23) to be code-switched exactly like an ordinal -- the
        # English number word after whatever isiZulu prefix the text already carries ("ngo-twenty-two October"),
        # with no "first"/"second". An explicit construction (ngomhla ka-22 ..., umhla ..., mhla ...) keeps the
        # native isiZulu reading above.
        english_month = _ZU_MONTH_ENGLISH_CODE_SWITCH_BY_ALIAS.get(match.group("month").casefold(), match.group("month"))
        date = f"{_code_switch_number_word(day)} {english_month}"
    else:
        date = f"mhla {_zulu_date_subject_day(day)} ku{month}"
    # The trailing year of a day+month+year date used to be left as raw digits (the voice then read it with Zulu-accented English).  A year is said like every other year
    # (human decision 2026-11-10/11: all numbers are code-switched), and a person's spelling of it (a year entry such as 2006) applies here too.
    digits = re.search(r"(?:19|20)[0-9]{2}", year)
    if digits is None:
        return date + year
    return date + year[:digits.start()] + _zulu_year_tts(int(digits.group()))


# A year with no day attached, immediately preceded by a month name -- e.g.
# "ngoDisemba 2024" (_ZU_MONTH_PATTERN already includes the "ngo"-prefixed
# form as one of its alternatives, matching _ZU_CALENDAR_DATE's own month
# handling). Matches the whole "month year" span so it wins over the
# unrelated bare-reference-number mechanism under apply()'s greedy
# leftmost/longest selection (this match starts earlier, at the month, than
# a bare-number match starting at the year digits alone).
# Reuses _GLUED_PREFIX_LOOKBEHIND (defined near the top of this file for the
# exact same "short Zulu prefix glued directly onto a capitalized token, no
# space" shape already proven for code-switched proper nouns, e.g.
# "uBrown Mogotsi") rather than enumerating specific prefix forms one at a
# time -- real production text glues arbitrary concord prefixes onto a month
# name depending on grammatical agreement (e.g. "lwangoNovemba", class-11
# "lwa-" + the already-recognized "ngo-" month alias), and a fixed prefix
# list would need a new entry for every noun class this could ever agree
# with. See _ZU_MONTH_BARE_DAY below for the real defect this fixes.
_ZU_MONTH_START_BOUNDARY = rf"(?:(?<!\w)|{_GLUED_PREFIX_LOOKBEHIND})"
_ZU_MONTH_YEAR_ONLY = re.compile(
    rf"{_ZU_MONTH_START_BOUNDARY}(?P<month>{_ZU_MONTH_PATTERN})(?P<year>\s*,?\s*(?:19|20)[0-9]{{2}})(?!\w)",
    re.IGNORECASE | re.UNICODE,
)
# A bare day-of-month number with no ordinal suffix, immediately following a
# month name -- e.g. "Novemba 1" (mirroring English "November 1" word order,
# as opposed to the day-before-month "mhla ka-3 Mashi" order _ZU_CALENDAR_DATE
# already handles). The digit-count cap (1-2 digits, 1-31) means this can
# never collide with a 4-digit year match above; `(?!\w)` excludes an
# ordinal-suffixed form like "1st"/"4th", which is a separate, already-solved
# concern (the turn-block literal-preservation check, not TTS pronunciation).
#
# Real user-reported production defect (job fb3d08b63fed4d90922b08f7e325b906,
# 2026-09-07): the committed Zulu translation of "ahead of the November 1
# local government elections" reads a bare "1" with no date-reading treatment
# at all, and Azure's own raw number reading came out sounding like "on", not
# "1". First fixed as a Zulu-month + Zulu-phonetic-cardinal hybrid
# ("Novemba wani") -- confirmed working via real TTS+STT round trip -- but
# real user feedback redirected this: "we should be code switching to
# 'November first'... most native speakers in South Africa code switch dates
# to english instead of the native pronunciation." Re-verified live: plain
# "November first" (full English spelling, English ordinal) round-trips
# cleanly; the SAME day-number in a Zulu-spelled-month sentence ("Novemba
# first") mispronounces the ordinal as "fast" -- the month's own spelling
# measurably affects how the following word gets read, not just the digit
# itself. See _ZU_MONTH_ENGLISH_CODE_SWITCH_BY_ALIAS above and
# _english_ordinal_day_word below.
_ZU_MONTH_BARE_DAY = re.compile(
    rf"{_ZU_MONTH_START_BOUNDARY}(?P<month>{_ZU_MONTH_PATTERN})(?P<sep>\s*,?\s*)(?P<day>[1-9]|[12][0-9]|3[01])(?!\w)",
    re.IGNORECASE | re.UNICODE,
)

_ZU_MONTH_STANDALONE = re.compile(rf"{_ZU_MONTH_START_BOUNDARY}(?P<month>{_ZU_MONTH_PATTERN})(?!\w)", re.IGNORECASE | re.UNICODE)

_ZU_ENGLISH_ORDINAL_ONES = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
    6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth",
}
_ZU_ENGLISH_ORDINAL_TEENS = {
    10: "tenth", 11: "eleventh", 12: "twelfth", 13: "thirteenth", 14: "fourteenth",
    15: "fifteenth", 16: "sixteenth", 17: "seventeenth", 18: "eighteenth", 19: "nineteenth",
}
_ZU_ENGLISH_ORDINAL_TENS = {
    2: "twentieth", 3: "thirtieth",
}


def _english_ordinal_day_word(value: int) -> str:
    """Render 1-31 as a plain English ordinal word ("1" -> "first", "21" ->
    "twenty-first") -- only "1" (the real reported case) has been directly
    live-verified round-tripping cleanly after an English month name; the
    rest follow standard English ordinal formation and are shipped on the
    same "code switch dates to English" direction the user confirmed
    generally applies for South African isiZulu speech, not individually
    re-verified for every day.
    """
    if value < 10:
        return _ZU_ENGLISH_ORDINAL_ONES[value]
    if value < 20:
        return _ZU_ENGLISH_ORDINAL_TEENS[value]
    tens, ones = divmod(value, 10)
    if not ones:
        return _ZU_ENGLISH_ORDINAL_TENS[tens]
    return f"{_ZU_YEAR_TENS[tens]}-{_ZU_ENGLISH_ORDINAL_ONES[ones]}"
# A year with no day or month attached, referenced via the Zulu possessive
# "ka-" glue -- e.g. "ka-2024" ("of 2024"), a real, common standalone way of
# naming a year in isiZulu (also seen as "ngonyaka ka-2024", "the year of
# 2024"). Excluded from a longer digit run so a genuine multi-digit
# reference number glued the same way is never mistaken for a year.
#
# Real user-reported production defect (job 8372120960474ef6b1d75af7de51a605,
# "kuka-2025" pronounced as a raw cardinal "two thousand and twenty-five"
# instead of a year): the locative-infinitive prefix "ku-" glued directly
# onto the possessive "ka-" ("kuka-2024"/"kuka-2025", e.g. "ngasekupheleni
# kuka-2024" -- "towards the end of 2024") is a real, common isiZulu
# construction, but the original `(?<!\w)` lookbehind required NO word
# character immediately before "ka-", so "kuka-" never matched at all --
# both years fell through to Azure's own raw locale-default number reading.
# The optional leading "ku" is matched as part of `prefix` (so the rebuilt
# text keeps it, e.g. "kuka-twenty twenty-five") and the boundary check
# still applies before whichever prefix actually starts, so an unrelated
# word merely ending in "u" immediately before "ka-YYYY" is still excluded
# exactly as before -- only the specific "ku"+"ka-" glue is now recognized.
# A year after any of the hyphenated prepositions ("ngo-2021", "u-2029", "sika-2015") is said in English like the "ka-" one (listener, 2026-11-09:
# "ngo-2021" went to the voice as raw digits and its last "1" was not "wan").
_ZU_KA_YEAR = re.compile(
    r"(?<![\w-])(?P<prefix>(?:(?:ku)?ka|sika|ngo|nga|na|ne|no|wa|we|ya|u|e|(?-i:[a-z]{0,4})wezi)-)(?P<year>(?:19|20)[0-9]{2})(?!\w)",          # the "wezi" family (wezi-, owezi-, ngowezi-, yowezi-) is a year form; "elingu-2024" is a docket number
    re.IGNORECASE | re.UNICODE,
)
# The English "of" the translator leaves between a day and its month ("Kusukela ngo-4th of November"). Listener, 2026-11-08: it must be
# said "ngo-fooo Novemba" (first tried with "ka" between, then taken out by ear). Only the connector and the month are taken here (the day is the ordinal's own entry, "4th" -> "fooo", which
# ends where this begins), so a day the lexicon spells keeps its spelling, and the English "of month" is replaced by the everyday month name alone.
_ZU_ENGLISH_OF_MONTH = re.compile(
    rf"(?:(?<=\d\s)|(?<=\d(?:st|nd|rd|th)\s))of\s+(?P<month>{_ZU_MONTH_PATTERN})(?!\w)",
    re.IGNORECASE | re.UNICODE,
)


def written_ordinal(day: int) -> str:
    """4 -> ``4th``, 22 -> ``22nd``: how a day is written in English, the key its spelling is kept under in a job's lexicon."""
    if 10 <= day % 100 <= 20:
        return f"{day}th"
    return f"{day}" + {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")


def _zulu_dynamic_date_candidates(
    text: str,
    *,
    language: str,
    day_word: Callable[[int], str | None] | None = None,
) -> list[tuple[int, int, PronunciationEntry]]:
    if language.casefold() != "zu-za":
        return []
    candidates: list[tuple[int, int, PronunciationEntry]] = []
    consumed: list[tuple[int, int]] = []
    for match in _ZU_CALENDAR_DATE.finditer(text):
        before = match.group(0)
        after = _zulu_native_date_tts(match)
        consumed.append((match.start(), match.end()))
        if before.casefold() == after.casefold():
            continue
        candidates.append(
            (
                match.start(),
                match.end(),
                PronunciationEntry(
                    display_text=before,
                    spoken_text=before,
                    tts_text=after,
                    language=language,
                    source="application_default",
                    confidence=1.0,
                    kind="date",
                    notes=(
                        "Application-controlled native isiZulu calendar reading",
                        ZU_NATIVE_DATE_PRONUNCIATION_VERSION,
                    ),
                ),
            )
        )
    for match in _ZU_MONTH_YEAR_ONLY.finditer(text):
        # A month+year already covered by a full day+month+year date match
        # above (the month is inside that larger match) must not also get a
        # second, overlapping candidate here.
        if any(start <= match.start() < end for start, end in consumed):
            continue
        before = match.group(0)
        year_raw = match.group("year")
        digits = re.search(r"(?:19|20)[0-9]{2}", year_raw)
        if digits is None:
            continue
        separator = ", " if "," in year_raw else " "
        after = _ZU_MONTH_ENGLISH_CODE_SWITCH_BY_ALIAS.get(match.group("month").casefold(), match.group("month")) + separator + _zulu_year_tts(int(digits.group()))          # the month is said in English too (OmniVoice reads English months well; the Azure-era Zulu spelling "Ephreli" came out with a swallowed syllable), as it is with a day
        candidates.append(
            (
                match.start(),
                match.end(),
                PronunciationEntry(
                    display_text=before,
                    spoken_text=before,
                    tts_text=after,
                    language=language,
                    source="application_default",
                    confidence=1.0,
                    kind="date",
                    notes=(
                        "Application-controlled English year-style reading "
                        "for a month-only year with no day attached",
                        ZU_NATIVE_YEAR_PRONUNCIATION_VERSION,
                        "Approved/display digits remain immutable",
                    ),
                ),
            )
        )
    for match in _ZU_MONTH_BARE_DAY.finditer(text):
        # A month+year already covered by a full calendar-date match or a
        # month-year-only match above must not also get a second, overlapping
        # candidate here (defensive -- the digit-count cap already prevents a
        # 4-digit year from ever matching this pattern in the first place).
        if any(start <= match.start() < end for start, end in consumed):
            continue
        before = match.group(0)
        english_month = _ZU_MONTH_ENGLISH_CODE_SWITCH_BY_ALIAS.get(
            match.group("month").casefold(), match.group("month"),
        )
        # the day as the job's rules spell it ("4th" -> "fooo", the English number), else the plain English ordinal
        after = english_month + match.group("sep") + ((day_word(int(match.group("day"))) if day_word else None) or _english_ordinal_day_word(int(match.group("day"))))
        candidates.append(
            (
                match.start(),
                match.end(),
                PronunciationEntry(
                    display_text=before,
                    spoken_text=before,
                    tts_text=after,
                    language=language,
                    source="application_default",
                    confidence=1.0,
                    kind="date",
                    notes=(
                        "Application-controlled English code-switch reading "
                        "for a bare day-of-month with no ordinal suffix",
                        ZU_NATIVE_YEAR_PRONUNCIATION_VERSION,
                        "Approved/display digits remain immutable",
                    ),
                ),
            )
        )
    for match in _ZU_KA_YEAR.finditer(text):
        before = match.group(0)
        after = match.group("prefix") + _zulu_year_tts(int(match.group("year")))
        candidates.append(
            (
                match.start(),
                match.end(),
                PronunciationEntry(
                    display_text=before,
                    spoken_text=before,
                    tts_text=after,
                    language=language,
                    source="application_default",
                    confidence=1.0,
                    kind="date",
                    notes=(
                        "Application-controlled English year-style reading "
                        "for a Zulu-possessive 'ka-' year reference",
                        ZU_NATIVE_YEAR_PRONUNCIATION_VERSION,
                        "Approved/display digits remain immutable",
                    ),
                ),
            )
        )
    for match in _ZU_ENGLISH_OF_MONTH.finditer(text):
        before = match.group(0)
        candidates.append(
            (
                match.start(),
                match.end(),
                PronunciationEntry(
                    display_text=before,
                    spoken_text=before,
                    tts_text=_ZU_MONTH_LOANWORD_BY_ALIAS[match.group("month").casefold()],
                    language=language,
                    source="application_default",
                    confidence=1.0,
                    kind="date",
                    notes=(
                        "Application-controlled everyday isiZulu month name for the English 'of <month>' after a day",
                        ZU_NATIVE_YEAR_PRONUNCIATION_VERSION,
                        "Approved/display text remains immutable",
                    ),
                ),
            )
        )
    for match in _ZU_MONTH_STANDALONE.finditer(text):
        # a month named on its own ("ngoJulayi wonyaka owedlule"): said in English like every month with a day or a year; only a capitalised month ("ngoJulayi", not a lower-case word that happens to spell one)
        taken = [(start, end) for start, end, *_ in candidates] + consumed
        if any(start <= match.start() < end or match.start() <= start < match.end() for start, end in taken):
            continue
        month = match.group("month")
        if not any(ch.isupper() for ch in month):
            continue
        english_month = _ZU_MONTH_ENGLISH_CODE_SWITCH_BY_ALIAS.get(month.casefold(), month)
        if english_month == month:
            continue
        candidates.append(
            (
                match.start(),
                match.end(),
                PronunciationEntry(
                    display_text=month,
                    spoken_text=month,
                    tts_text=english_month,
                    language=language,
                    source="application_default",
                    confidence=1.0,
                    kind="date",
                    notes=("Application-controlled English code-switch reading for a month named on its own", ZU_NATIVE_YEAR_PRONUNCIATION_VERSION, "Approved/display text remains immutable"),
                ),
            )
        )
    return candidates


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _safe_literal(value: str, label: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError(f"{label} is required")
    if "<" in text or ">" in text or _CONTROL.search(text):
        raise ValueError(f"{label} must be plain text, not XML or control data")
    return text


def _validate_reviewed_at(value: str | None) -> None:
    if value is None:
        return
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise ValueError("reviewed_at must be an ISO-8601 timestamp") from exc


@dataclass(frozen=True)
class PronunciationEntry:
    display_text: str
    spoken_text: str
    tts_text: str
    language: str = "zu-ZA"
    source: str = "human_review"
    reviewed_by: str | None = None
    reviewed_at: str | None = None
    confidence: float = 1.0
    notes: tuple[str, ...] = ()
    kind: str = "other"
    aliases: tuple[str, ...] = ()
    entry_id: str | None = None
    schema_version: str = PRONUNCIATION_ENTRY_SCHEMA_VERSION
    # Optional per-voice tts_text overrides, e.g. {"zu-ZA-ThandoNeural": "raysizim"}.
    # A voice absent from this mapping (including any voice added to the roster
    # after this entry was written) always falls back to the shared `tts_text`
    # above -- this can only ever narrow a substitution's effect to a specific,
    # already-measured voice, never silently broaden it. Stored as a tuple of
    # (voice, text) pairs for hashability/immutability, matching this
    # dataclass's own `notes`/`aliases` convention; accepts a plain mapping too.
    tts_text_by_voice: tuple[tuple[str, str], ...] | Mapping[str, str] = ()

    def __post_init__(self) -> None:
        if self.schema_version != PRONUNCIATION_ENTRY_SCHEMA_VERSION:
            raise ValueError("Unsupported pronunciation entry schema")
        object.__setattr__(self, "display_text", _safe_literal(self.display_text, "display_text"))
        object.__setattr__(self, "spoken_text", _safe_literal(self.spoken_text, "spoken_text"))
        object.__setattr__(self, "tts_text", _safe_literal(self.tts_text, "tts_text"))
        if not re.fullmatch(r"[A-Za-z]{2,3}(?:-[A-Za-z]{2,4})?", self.language):
            raise ValueError("language must be a locale such as zu-ZA")
        if not self.source.strip():
            raise ValueError("source is required")
        if self.kind not in PRONUNCIATION_KINDS:
            raise ValueError(f"Unsupported pronunciation kind: {self.kind}")
        if not 0 <= float(self.confidence) <= 1:
            raise ValueError("confidence must be between 0 and 1")
        _validate_reviewed_at(self.reviewed_at)
        notes = tuple(str(note) for note in self.notes)
        aliases = tuple(_safe_literal(alias, "alias") for alias in self.aliases)
        object.__setattr__(self, "notes", notes)
        object.__setattr__(self, "aliases", aliases)
        raw_voice_map = self.tts_text_by_voice
        pairs = raw_voice_map.items() if isinstance(raw_voice_map, Mapping) else raw_voice_map
        voice_map: list[tuple[str, str]] = []
        seen_voices: set[str] = set()
        for voice_name, voice_text in pairs:
            voice_name = str(voice_name).strip()
            if not voice_name:
                raise ValueError("tts_text_by_voice keys must be non-empty voice names")
            if voice_name in seen_voices:
                raise ValueError(f"Duplicate tts_text_by_voice entry for voice {voice_name!r}")
            seen_voices.add(voice_name)
            voice_map.append((voice_name, _safe_literal(voice_text, f"tts_text_by_voice[{voice_name}]")))
        object.__setattr__(self, "tts_text_by_voice", tuple(sorted(voice_map)))
        if self.entry_id is None:
            identity = {
                "display_text": self.display_text,
                "spoken_text": self.spoken_text,
                "tts_text": self.tts_text,
                "language": self.language,
                "kind": self.kind,
                "source": self.source,
            }
            # Only included when non-empty, so an entry that never used this
            # field keeps computing the exact same entry_id it always has.
            if self.tts_text_by_voice:
                identity["tts_text_by_voice"] = [list(pair) for pair in self.tts_text_by_voice]
            object.__setattr__(
                self, "entry_id", "pron_" + hashlib.sha256(_canonical_json(identity).encode()).hexdigest()[:16]
            )
        elif not re.fullmatch(r"[A-Za-z0-9_.:-]+", self.entry_id):
            raise ValueError("entry_id contains unsupported characters")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PronunciationEntry":
        allowed = {item.name for item in fields(cls)}
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"Unknown pronunciation entry fields: {sorted(unknown)}")
        return cls(
            **{
                **dict(value),
                "notes": tuple(value.get("notes") or ()),
                "aliases": tuple(value.get("aliases") or ()),
                "tts_text_by_voice": dict(value.get("tts_text_by_voice") or {}),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["notes"] = list(self.notes)
        value["aliases"] = list(self.aliases)
        value["tts_text_by_voice"] = dict(self.tts_text_by_voice)
        return value

    def tts_text_for_voice(self, voice: str | None) -> str:
        """The TTS-application text for a specific Azure voice, falling back to
        the shared ``tts_text`` when no voice is given or this entry carries no
        override for it."""
        if voice:
            for voice_name, voice_text in self.tts_text_by_voice:
                if voice_name == voice:
                    return voice_text
        return self.tts_text

    def match_texts(self) -> tuple[str, ...]:
        seen: set[str] = set()
        values: list[str] = []
        for value in (self.spoken_text, self.display_text, *self.aliases):
            folded = value.casefold()
            if folded not in seen:
                seen.add(folded)
                values.append(value)
        return tuple(values)


@dataclass(frozen=True)
class PronunciationSubstitution:
    entry_id: str
    kind: str
    display_text: str
    spoken_text: str
    tts_text: str
    before: str
    after: str
    source_start: int
    source_end: int
    source: str
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PronunciationResult:
    spoken_text: str
    tts_text: str
    substitutions: tuple[PronunciationSubstitution, ...]
    dictionary_version: str
    dictionary_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "spoken_text": self.spoken_text,
            "tts_text": self.tts_text,
            "substitutions": [item.to_dict() for item in self.substitutions],
            "dictionary_version": self.dictionary_version,
            "dictionary_sha256": self.dictionary_sha256,
        }


# -- the item classes ---------------------------------------------------------------------------------------------------------
# Turning written text into the text a voice reads is "text normalisation", and the standard way to organise it is by semiotic class: each kind of item (a date, an amount, a figure,
# an ordinal, a title, letters said one by one ...) has its own detector and its own spoken-form generator.  The Azure zu-ZA voices ignore SSML <say-as> and <phoneme> (measured
# 2026-11-11), so this front end has to be ours.  Every class below answers one question the same way: "which spans of this text are mine, and what are they said as?"  A defect a
# listener hears is first CLASSIFIED (which item is it?) and fixed in that class, not patched beside it.  What a person's ear can override in each class is stated with it.
@dataclass(frozen=True)
class SpokenContext:
    """What a class may need to find its items: the text and language, the voice, and the person's decisions found in the dictionary."""

    text: str
    language: str
    voice: str | None
    day_word: Callable[[int], str | None]
    figure_overrides: Mapping[str, str]
    reviewed_entry: Callable[[str], "PronunciationEntry | None"]


@dataclass(frozen=True)
class ItemClass:
    name: str
    kinds: frozenset[str]          # the entry kinds a caller may ask for that this class answers (None asked = every class runs)
    find: Callable[[SpokenContext], Iterable[tuple[int, int, "PronunciationEntry"]]]
    example: str                   # one written item and what it is said as, for the record and the tests
    ear_override: str              # what the listener's committed spelling replaces in this class


ITEM_CLASSES: tuple[ItemClass, ...] = (
    ItemClass("date", frozenset({"date"}), lambda c: _zulu_dynamic_date_candidates(c.text, language=c.language, day_word=c.day_word),
              "ngoNovemba 4 -> ngoNovemba fooo", "the day (an ordinal entry such as 4th); the year (a year entry such as 2006)"),
    ItemClass("currency", frozenset({"currency"}), lambda c: _zulu_dynamic_currency_candidates(c.text, language=c.language),
              "u-R4,500 -> izinkulungwane ezine namakhulu amahlanu zamaRandi", "nothing yet"),
    ItemClass("time", frozenset({"english_code_switch", "number"}), lambda c: _zulu_dynamic_time_candidates(c.text, language=c.language, override=c.figure_overrides),
              "ngo-9.30 -> ngo-nayn thethi", "the whole time, by its written form (an entry such as 9.30)"),
    ItemClass("figure", frozenset({"number", "currency"}), lambda c: _without_times(c.text, _zulu_dynamic_number_candidates(c.text, language=c.language, override=c.figure_overrides)),
              "ku-75.8% -> ku-seventy-fayiv-phoynt-eyt wamaphesenti,   eSection 79 -> eSection seventy-nayn", "everything after the Zulu prefix (an entry such as 75.8% or 79)"),
    ItemClass("reference_number", frozenset({"english_code_switch", "number"}), lambda c: _zulu_dynamic_reference_number_candidates(c.text, language=c.language),
              "ikhodi 12345 -> ikhodi wan tuu triiy four fayiv", "nothing yet"),
    ItemClass("legal_number", frozenset({"english_code_switch", "number"}), lambda c: _zulu_dynamic_legal_number_candidates(c.text, language=c.language),
              "ngesitatimende sika-204 -> ngesitatimende sika-tuu-ow-four", "nothing yet"),
    ItemClass("phone_number", frozenset({"english_code_switch", "number"}), lambda c: _zulu_dynamic_phone_number_candidates(c.text, language=c.language),
              "shayela 082 123 4567 -> shayela zeeroh eyt tuu, wan tuu triiy, four fayiv seeks seven", "nothing yet"),
    ItemClass("ordinal", frozenset({"english_code_switch", "number"}), lambda c: _zulu_dynamic_ordinal_candidates(c.text, language=c.language),
              "owesi-10 -> owesi-ten", "nothing yet"),
    ItemClass("title", frozenset({"other"}), lambda c: _zulu_dynamic_honorific_candidates(c.text, language=c.language),
              "sinoDkt Arthur -> sinoDokotela Arthur", "nothing yet"),
    ItemClass("initialism", frozenset({"initials"}), lambda c: _zulu_dynamic_prefixed_initialism_candidates(c.text, language=c.language, reviewed_entry=c.reviewed_entry("kzn")),
              "i-MK -> i-Em Khey", "the letters' spelling (an initials entry such as MK)"),
)


def item_class_table() -> list[dict[str, str]]:
    """The classes as rows (name, example, what the ear can override): for the docs, the tests and the audit."""
    return [{"class": c.name, "example": c.example, "ear_override": c.ear_override} for c in ITEM_CLASSES]


@dataclass(frozen=True)
class PronunciationDictionary:
    dictionary_version: str
    entries: tuple[PronunciationEntry, ...] = ()
    job_overrides: tuple[PronunciationEntry, ...] = ()
    language: str = "zu-ZA"
    job_id: str | None = None
    schema_version: str = PRONUNCIATION_DICTIONARY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != PRONUNCIATION_DICTIONARY_SCHEMA_VERSION:
            raise ValueError("Unsupported pronunciation dictionary schema")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", self.dictionary_version):
            raise ValueError("dictionary_version must be a safe version label, for example 1.0.0 or v1")
        entries = tuple(
            entry if isinstance(entry, PronunciationEntry) else PronunciationEntry.from_dict(entry)
            for entry in self.entries
        )
        overrides = tuple(
            entry if isinstance(entry, PronunciationEntry) else PronunciationEntry.from_dict(entry)
            for entry in self.job_overrides
        )
        object.__setattr__(self, "entries", entries)
        object.__setattr__(self, "job_overrides", overrides)
        for entry in (*entries, *overrides):
            if entry.language.casefold() != self.language.casefold():
                raise ValueError("Pronunciation entry language does not match dictionary language")
        for label, scoped in (("global", entries), ("job override", overrides)):
            entry_ids = [entry.entry_id for entry in scoped]
            if len(entry_ids) != len(set(entry_ids)):
                raise ValueError(f"Pronunciation entry IDs must be unique within {label} scope")
        if overrides and not self.job_id:
            raise ValueError("job_overrides require a job-local job_id")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PronunciationDictionary":
        if value.get("schema_version") != PRONUNCIATION_DICTIONARY_SCHEMA_VERSION:
            raise ValueError("Unsupported pronunciation dictionary schema")
        allowed = {
            "schema_version",
            "dictionary_version",
            "language",
            "job_id",
            "entries",
            "job_overrides",
            "dictionary_sha256",
        }
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"Unknown pronunciation dictionary fields: {sorted(unknown)}")
        dictionary = cls(
            dictionary_version=str(value["dictionary_version"]),
            language=str(value.get("language", "zu-ZA")),
            job_id=value.get("job_id"),
            entries=tuple(PronunciationEntry.from_dict(item) for item in value.get("entries") or []),
            job_overrides=tuple(PronunciationEntry.from_dict(item) for item in value.get("job_overrides") or []),
        )
        expected = value.get("dictionary_sha256")
        if expected is not None and expected != dictionary.sha256:
            raise ValueError("Pronunciation dictionary hash mismatch")
        return dictionary

    def _without_hash(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "dictionary_version": self.dictionary_version,
            "language": self.language,
            "job_id": self.job_id,
            "entries": [entry.to_dict() for entry in self.entries],
            "job_overrides": [entry.to_dict() for entry in self.job_overrides],
        }

    @property
    def sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self._without_hash()).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {**self._without_hash(), "dictionary_sha256": self.sha256}

    def with_job_overrides(
        self,
        job_id: str,
        overrides: Iterable[PronunciationEntry | Mapping[str, Any]],
    ) -> "PronunciationDictionary":
        if not str(job_id).strip():
            raise ValueError("job_id is required for job pronunciation overrides")
        return PronunciationDictionary(
            dictionary_version=self.dictionary_version,
            entries=self.entries,
            job_overrides=tuple(
                item if isinstance(item, PronunciationEntry) else PronunciationEntry.from_dict(item)
                for item in overrides
            ),
            language=self.language,
            job_id=str(job_id),
        )

    def apply(
        self,
        spoken_text: str,
        *,
        kinds: set[str] | None = None,
        voice: str | None = None,
    ) -> PronunciationResult:
        years: dict[str, str] = {}          # years a person spelled by ear ("2006"): this job's entries first, then the shared ones
        for listed in [*self.job_overrides, *self.entries]:
            if listed.kind == "english_code_switch":
                for shown in listed.match_texts():
                    if re.fullmatch(r"(?:19|20)\d{2}", shown) and shown not in years and listed.tts_text_for_voice(voice):
                        years[shown] = listed.tts_text_for_voice(voice)
        tens: dict[str, str] = {}          # tens words a person spelled by ear ("seventy"): one choice for every figure in that ten
        for listed in [*self.job_overrides, *self.entries]:
            if listed.kind == "english_code_switch":
                for shown in listed.match_texts():
                    if shown.casefold() in TENS_WORDS and shown.casefold() not in tens and listed.tts_text_for_voice(voice):
                        tens[shown.casefold()] = listed.tts_text_for_voice(voice)
        token = _YEAR_OVERRIDE.set(years)
        tens_token = _TENS_OVERRIDE.set(tens)
        try:
            return self._apply(spoken_text, kinds=kinds, voice=voice)
        finally:
            _TENS_OVERRIDE.reset(tens_token)
            _YEAR_OVERRIDE.reset(token)

    def _apply(
        self,
        spoken_text: str,
        *,
        kinds: set[str] | None = None,
        voice: str | None = None,
    ) -> PronunciationResult:
        """``voice``, when given, selects a matched entry's per-voice
        `tts_text_by_voice` override (falling back to its shared `tts_text`
        for any voice not listed) -- lets the same source text render
        differently for a voice with a confirmed, measured pronunciation
        defect without touching every other configured voice's own,
        already-working default."""
        text = _safe_literal(spoken_text, "spoken_text")
        candidates: list[tuple[int, int, int, int, str, PronunciationEntry]] = []
        scoped_entries = [(0, entry) for entry in self.job_overrides] + [(1, entry) for entry in self.entries]
        for scope_priority, entry in scoped_entries:
            if kinds is not None and entry.kind not in kinds:
                continue
            for match_text in entry.match_texts():
                if entry.kind == "english_code_switch" and _WHOLE_FIGURE_ENTRY.fullmatch(match_text):
                    continue          # a whole-number figure entry is spoken only by the figure rule (see figure_overrides below)
                # Short (<4 char) all-caps entries -- initialisms/acronyms like "DA",
                # "MK", "ANC" -- are exactly the ones prone to an accidental substring
                # collision under IGNORECASE (e.g. "da" inside "Rabanda"). Only relax
                # the start boundary for a genuinely long-enough proper-noun match.
                glue_needs_capital = False
                glued_initialism = False
                if match_text[:1].isupper() and len(match_text) >= 4 and entry.kind not in {"initials", "acronym"}:
                    start_boundary = rf"(?:(?<!\w)|{_GLUED_PREFIX_LOOKBEHIND})"
                elif len(match_text) >= 4 and entry.kind not in {"initials", "acronym"}:
                    # A reading saved in lowercase ("science") must still find the English word the Zulu glues a prefix onto ("weScience"): the
                    # Zulu writes that word with a capital, so a glued match is taken only when the text capitalises it, which keeps lowercase
                    # vocabulary from being matched inside longer isiZulu words.
                    start_boundary = rf"(?:(?<!\w)|{_GLUED_PREFIX_LOOKBEHIND})"
                    glue_needs_capital = True
                elif 2 <= len(match_text) <= 5 and match_text.isalpha() and match_text.isupper():
                    # An initialism with a lowercase Zulu prefix glued straight on ("eJB Marks", "kuSABC"): taken only where the text writes the
                    # letters in capitals after a lowercase prefix, which keeps "da" inside "Rabanda" from matching "DA".
                    start_boundary = rf"(?:(?<!\w)|{_GLUED_PREFIX_LOOKBEHIND})"
                    glue_needs_capital = True
                    glued_initialism = True
                else:
                    start_boundary = r"(?<!\w)"
                pattern = re.compile(
                    rf"{start_boundary}{re.escape(match_text)}(?!\w)", re.IGNORECASE | re.UNICODE
                )
                for match in pattern.finditer(text):
                    if glue_needs_capital and match.start() > 0 and re.match(r"\w", text[match.start() - 1]) and not text[match.start()].isupper():
                        continue
                    if glued_initialism and match.start() > 0 and re.match(r"\w", text[match.start() - 1]) and text[match.start():match.end()] != match_text:
                        continue          # a glued initialism must be written in capitals
                    candidates.append(
                        (
                            match.start(),
                            match.end(),
                            scope_priority,
                            -(match.end() - match.start()),
                            str(entry.entry_id),
                            entry,
                        )
                    )
        day_entries = [*self.job_overrides, *self.entries]

        def day_word(day: int) -> str | None:
            written = written_ordinal(day).casefold()
            for day_entry in day_entries:
                if any(value.casefold() == written for value in day_entry.match_texts()):
                    return day_entry.tts_text_for_voice(voice)
            return None

        figure_overrides: dict[str, str] = {}          # figures a person spelled by ear ("75.8%", "79"): this job's entries first, then the shared ones
        for _scope, listed in scoped_entries:
            if listed.kind == "english_code_switch":
                for shown in listed.match_texts():
                    if re.fullmatch(r"\d{1,2}(?:\.\d{1,3})?%?", shown) and shown not in figure_overrides and listed.tts_text_for_voice(voice):
                        figure_overrides[shown] = listed.tts_text_for_voice(voice)

        def reviewed_entry(word: str) -> "PronunciationEntry | None":
            return next((entry for _scope_priority, entry in scoped_entries if entry.kind == "initials" and any(v.casefold() == word for v in entry.match_texts())), None)

        context = SpokenContext(text=text, language=self.language, voice=voice, day_word=day_word, figure_overrides=figure_overrides, reviewed_entry=reviewed_entry)
        for item_class in ITEM_CLASSES:
            if kinds is None or kinds & item_class.kinds:
                for start, end, entry in item_class.find(context):
                    # Explicit job/global entries retain authority over the application fallback when both begin at the same span.
                    candidates.append((start, end, 2, -(end - start), str(entry.entry_id), entry))
        candidates.sort(key=lambda item: (item[0], item[2], item[3], item[4]))
        selected: list[tuple[int, int, PronunciationEntry]] = []
        occupied_until = -1
        for start, end, _scope, _length, _entry_id, entry in candidates:
            if start < occupied_until:
                continue
            selected.append((start, end, entry))
            occupied_until = end

        output: list[str] = []
        substitutions: list[PronunciationSubstitution] = []
        cursor = 0
        # words of one English name or term written together ("eNorth West University", "Municipal Structures Act") are said as ONE word: joined with hyphens, they flow
        joins = [index > 0 and _one_name(selected[index - 1], selected[index], text) for index in range(len(selected))]
        for index, (start, end, entry) in enumerate(selected):
            applied_tts_text = entry.tts_text_for_voice(voice)
            output.append("-" if joins[index] else text[cursor:start])
            output.append(applied_tts_text)
            # what is said next, not what was written: a day spelled "fooo" before "of November" (said "ka Novemba") has no vowel meeting it
            if index + 1 < len(selected):
                following = text[end:selected[index + 1][0]] + selected[index + 1][2].tts_text_for_voice(voice)
            else:
                following = text[end:]
            if not (index + 1 < len(selected) and joins[index + 1]):          # inside a joined name the two vowels sit in one word
                output.append(_name_vowel_hiatus_separator(applied_tts_text, entry.kind, following))
            before = text[start:end]
            substitutions.append(
                PronunciationSubstitution(
                    entry_id=str(entry.entry_id),
                    kind=entry.kind,
                    display_text=entry.display_text,
                    spoken_text=entry.spoken_text,
                    tts_text=applied_tts_text,
                    before=before,
                    after=applied_tts_text,
                    source_start=start,
                    source_end=end,
                    source=entry.source,
                    confidence=float(entry.confidence),
                )
            )
            cursor = end
        output.append(text[cursor:])
        return PronunciationResult(
            spoken_text=text,
            # a marker no rule used (after a small number, say) is dropped here: it is never spoken
            tts_text=_without_quote_marks(re.sub(re.escape(ZU_ENGLISH_MARKER), "", "".join(output), flags=re.IGNORECASE)),
            substitutions=tuple(substitutions),
            dictionary_version=self.dictionary_version,
            dictionary_sha256=self.sha256,
        )


_QUOTE_MARKS = re.compile("[“”„‟«»\"]")


def _without_quote_marks(text: str) -> str:
    """Double quote marks are never spoken and the Zulu voice does not ignore them: it said an extra "d" after a nickname written between them (Kheni uVusimuzi “Khethi” Matlala was heard as
    "Katie de Matlala" by a recogniser, and as "cat d matlala" by the listener; without the marks the "d" was gone, 2026-11-14).  Apostrophes and single quotes stay: they are part of words."""
    return _QUOTE_MARKS.sub("", text)


def apply_pronunciation_dictionary(
    spoken_text: str,
    dictionary: PronunciationDictionary,
) -> PronunciationResult:
    return dictionary.apply(spoken_text)


def normalise_numbers_for_tts(spoken_text: str, dictionary: PronunciationDictionary) -> PronunciationResult:
    return dictionary.apply(spoken_text, kinds={"number", "percentage", "currency"})


def normalize_numbers_for_tts(spoken_text: str, dictionary: PronunciationDictionary) -> PronunciationResult:
    return normalise_numbers_for_tts(spoken_text, dictionary)


def normalise_dates_for_tts(spoken_text: str, dictionary: PronunciationDictionary) -> PronunciationResult:
    return dictionary.apply(spoken_text, kinds={"date"})


def normalize_dates_for_tts(spoken_text: str, dictionary: PronunciationDictionary) -> PronunciationResult:
    return normalise_dates_for_tts(spoken_text, dictionary)


def expand_initials_for_tts(spoken_text: str, dictionary: PronunciationDictionary) -> PronunciationResult:
    return dictionary.apply(spoken_text, kinds={"initials", "acronym"})


def get_zulu_public_affairs_acronym_registry() -> tuple[dict[str, Any], ...]:
    """Return the application-owned 100-term South African pronunciation registry."""

    return tuple(
        {
            "token": item.token,
            "kind": item.kind,
            "tts_text": item.resolved_tts_text(),
            "aliases": list(item.aliases),
            "character_mode": item.character_mode,
        }
        for item in _ZU_SA_PUBLIC_AFFAIRS_ACRONYMS
    )


def with_default_organisation_initialisms(
    dictionary: PronunciationDictionary,
) -> PronunciationDictionary:
    """Add reviewed locale pronunciations without replacing job overrides."""

    locale = dictionary.language.casefold()
    if locale not in _SUPPORTED_SA_LANGUAGE_LOCALES:
        return dictionary

    zulu_specs = _ZU_SA_PUBLIC_AFFAIRS_ACRONYMS if locale == "zu-za" else ()
    region_initialisms = _ZU_REGION_CHARACTER_INITIALISMS if locale == "zu-za" else ()
    zulu_matches = {value.casefold() for item in zulu_specs for value in (item.token, *item.aliases)}
    region_matches = {value.casefold() for value in region_initialisms}
    pronunciations = {
        token: tts_text
        for token, tts_text in _SA_ORGANISATION_INITIALISMS.items()
        if token.casefold() not in zulu_matches
    }
    code_switches = _ZU_REVIEWED_CODE_SWITCH_PRONUNCIATIONS if locale == "zu-za" else {}
    code_switch_matches = {
        value.casefold()
        for display_text, (_tts_text, _kind, aliases) in code_switches.items()
        for value in (display_text, *aliases)
    }
    default_pronunciations = {
        value.casefold()
        for value in (
            *pronunciations,
            *zulu_matches,
            *region_matches,
            *code_switch_matches,
        )
    }
    retained_entries = tuple(
        entry
        for entry in dictionary.entries
        if not (
            entry.source == "application_default"
            and any(match.casefold() in default_pronunciations for match in entry.match_texts())
        )
    )
    known = {
        match.casefold() for entry in (*dictionary.job_overrides, *retained_entries) for match in entry.match_texts()
    }
    # Automated web research may preserve the visible spelling as its hidden
    # rendering. Application-reviewed code switches retain priority, including
    # literal full-entity surfaces such as ``The Hawks``. Human/job-authored
    # overrides retain priority.
    code_switch_authoritative_known = {
        match.casefold()
        for entry in (*dictionary.job_overrides, *retained_entries)
        if entry.source != "web_research"
        for match in entry.match_texts()
    }
    defaults = tuple(
        PronunciationEntry(
            display_text=initialism,
            spoken_text=initialism,
            tts_text=letter_names,
            language=dictionary.language,
            source="application_default",
            confidence=1.0,
            kind="initials",
            notes=("Reviewed South African organisation initialism",),
        )
        for initialism, letter_names in pronunciations.items()
        if initialism.casefold() not in known
    )
    zulu_defaults = tuple(
        PronunciationEntry(
            display_text=item.token,
            spoken_text=item.token,
            tts_text=item.resolved_tts_text(),
            language=dictionary.language,
            source="application_default",
            confidence=1.0 if item.kind == "initials" else 0.95,
            kind=item.kind,
            aliases=item.aliases,
            notes=(
                "Curated South African public-affairs pronunciation",
                "Registry v2026.07; practical high-frequency list, not an official ranking",
            ),
        )
        for item in zulu_specs
        if not any(value.casefold() in known for value in (item.token, *item.aliases))
    )
    region_defaults = tuple(
        PronunciationEntry(
            display_text=initialism,
            spoken_text=initialism,
            tts_text=initialism,
            language=dictionary.language,
            source="application_default",
            confidence=1.0,
            kind="initials",
            notes=(
                "Reviewed South African regional initialism",
                ZU_REGION_INITIALISM_PRONUNCIATION_VERSION,
                "Rendered with Azure character-mode SSML",
            ),
        )
        for initialism in sorted(region_initialisms)
        if initialism.casefold() not in known
    )
    code_switch_defaults = tuple(
        PronunciationEntry(
            display_text=display_text,
            spoken_text=display_text,
            tts_text=tts_text,
            language=dictionary.language,
            source="application_default",
            confidence=1.0,
            kind=kind,
            aliases=aliases,
            tts_text_by_voice=_ZU_VOICE_SPECIFIC_CODE_SWITCH_PRONUNCIATIONS.get(display_text, {}),
            notes=(
                "Application-controlled hidden TTS code-switch pronunciation",
                ZU_CODE_SWITCH_PRONUNCIATION_VERSION,
                (
                    "South African English pronunciation through a standard isiZulu Azure voice"
                    if kind in {"english_code_switch", "organisation_name"}
                    else "Reviewed isiZulu pronunciation of a foreign place name"
                ),
                *((ZU_ENGLISH_SERVICE_CODE_SWITCH_VERSION,) if display_text == "South African Police Service" else ()),
                *(
                    (ZU_ENGLISH_ENTITY_CODE_SWITCH_VERSION,)
                    if display_text in {"SA First Forum", "Hawks", "Justice College", "Brown Mogotsi", "Segeels", "Lincoln", "Brigitte"} else ()
                ),
                *(
                    (ZU_VOICE_SPECIFIC_PRONUNCIATION_VERSION,)
                    if display_text in _ZU_VOICE_SPECIFIC_CODE_SWITCH_PRONUNCIATIONS else ()
                ),
            ),
        )
        for display_text, (tts_text, kind, aliases) in code_switches.items()
        if not any(value.casefold() in code_switch_authoritative_known for value in (display_text, *aliases))
    )
    contextual_job_overrides = list(dictionary.job_overrides)
    known_job_matches = {value.casefold() for entry in contextual_job_overrides for value in entry.match_texts()}
    if locale == "zu-za":
        # A reviewed job override such as "noC Mackenzie" -> "no Makenzi"
        # declares that Azure/STT's isolated C is not part of the person's
        # name. Translation variants can legitimately change the isiZulu
        # prefix to uC or attach u directly to the name. Derive those contexts
        # from the reviewed override so every selected variant receives the
        # same pronunciation without hard-coding a particular person.
        for entry in dictionary.job_overrides:
            contextual_match = re.fullmatch(
                r"noC\s+(.+)",
                entry.display_text,
                re.IGNORECASE | re.UNICODE,
            )
            tts_match = re.fullmatch(
                r"no\s+(.+)",
                entry.tts_text,
                re.IGNORECASE | re.UNICODE,
            )
            if not contextual_match or not tts_match:
                continue
            display_name = contextual_match.group(1).strip()
            tts_name = tts_match.group(1).strip()
            for display_text in (
                f"uC {display_name}",
                f"u{display_name}",
            ):
                if display_text.casefold() in known_job_matches:
                    continue
                contextual_job_overrides.append(
                    PronunciationEntry(
                        display_text=display_text,
                        spoken_text=display_text,
                        tts_text=f"u {tts_name}",
                        language=dictionary.language,
                        source="job_override_context",
                        confidence=entry.confidence,
                        kind=entry.kind,
                        notes=(
                            "Derived from reviewed job-local noC name override",
                            ZU_CONTEXTUAL_NAME_PREFIX_VERSION,
                            f"source_entry_id={entry.entry_id}",
                        ),
                    )
                )
                known_job_matches.add(display_text.casefold())

    if (
        not defaults
        and not zulu_defaults
        and not region_defaults
        and not code_switch_defaults
        and retained_entries == dictionary.entries
        and tuple(contextual_job_overrides) == dictionary.job_overrides
    ):
        return dictionary
    return PronunciationDictionary(
        dictionary_version=dictionary.dictionary_version,
        entries=(
            *retained_entries,
            *defaults,
            *zulu_defaults,
            *region_defaults,
            *code_switch_defaults,
        ),
        job_overrides=tuple(contextual_job_overrides),
        language=dictionary.language,
        job_id=dictionary.job_id,
    )


_RESEARCHED_ORGANISATION_LEADING_INITIALISM = re.compile(
    r"^(?P<initialism>[A-Z]{2,5})(?P<tail>\s+\S.*)$",
    re.UNICODE,
)


def with_web_researched_organisation_pronunciations(
    dictionary: PronunciationDictionary,
    research: Mapping[str, Any] | None,
) -> PronunciationDictionary:
    """Promote grounded entity pronunciations into scoped hidden TTS aliases.

    The historical function name is retained for API compatibility. New
    research can supply a conservative ``zu-ZA`` TTS rendering for any entity;
    older artifacts still receive the reviewed leading-initialism fallback.
    Visible and spoken text always retain canonical editorial spelling.
    """

    if dictionary.language.casefold() != "zu-za":
        return dictionary
    retained_overrides = tuple(entry for entry in dictionary.job_overrides if entry.source != "web_research")
    base = dictionary.with_job_overrides(dictionary.job_id, retained_overrides)
    if not isinstance(research, Mapping):
        return base
    known = {value.casefold() for entry in (*base.entries, *base.job_overrides) for value in entry.match_texts()}
    generated: list[PronunciationEntry] = []
    for raw_item in research.get("accepted_corrections") or ():
        if not isinstance(raw_item, Mapping):
            continue
        entity_type = str(raw_item.get("entity_type") or "other_name").casefold()
        try:
            confidence = float(raw_item.get("confidence") or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        source_urls = tuple(
            str(value).strip()
            for value in (raw_item.get("grounded_source_urls") or raw_item.get("source_urls") or ())
            if str(value).strip()
        )
        canonical = str(raw_item.get("canonical_text") or "").strip()
        if not canonical or canonical.casefold() in known:
            continue
        pronunciation_mode = str(raw_item.get("pronunciation_mode") or "unknown").casefold()
        pronunciation_urls = tuple(
            str(value).strip()
            for value in (raw_item.get("grounded_pronunciation_evidence_urls") or ())
            if str(value).strip()
        )
        pronunciation_tts_text = str(raw_item.get("pronunciation_tts_text") or "").strip()
        try:
            pronunciation_confidence = float(raw_item.get("pronunciation_confidence") or 0.0)
        except (TypeError, ValueError):
            pronunciation_confidence = 0.0
        # Phase 18: a real TTS+STT round trip (native_dub.py's
        # _verify_pronunciation_corrections_round_trip) may have already
        # checked this exact respelling against actual Azure audio and found
        # it does NOT recover better than the raw spelling -- an explicit
        # False here means "we tried and it didn't work," not "unknown," and
        # must block promotion the same way a missing pronunciation_urls does.
        # A missing field (older artifacts, or verification never ran because
        # no Speech credentials were configured) defaults to True so every
        # cached artifact from before this feature existed keeps working.
        round_trip_verified = raw_item.get("round_trip_verified", True) is not False
        # Phase 24: a self-supervised guess (native_dub.py's
        # _request_self_supervised_pronunciation_candidates, used when web
        # research found no pronunciation evidence at all -- a real,
        # confirmed limitation for local/lesser-known names, not a bug) has
        # no pronunciation_urls by construction. An EXPLICIT, CONFIRMED
        # round-trip pass is real, direct acoustic evidence -- arguably
        # stronger than a URL, since it tests the actual claim rather than
        # inferring it from text -- so it is accepted as an alternative
        # evidence source. Gated on the round-trip having ACTUALLY run and
        # ACTUALLY passed (not just "verification never ran," which defaults
        # true above for backward compatibility) so an unverified guess can
        # never slip through this path.
        has_confirmed_round_trip = (
            raw_item.get("round_trip_verified") is True
            and raw_item.get("round_trip_candidate_score") is not None
        )
        if (
            pronunciation_tts_text
            and pronunciation_confidence >= 0.9
            and pronunciation_mode in {"initialism", "acronym", "word_name"}
            and (pronunciation_urls or has_confirmed_round_trip)
            and round_trip_verified
        ):
            if pronunciation_tts_text.casefold() == canonical.casefold():
                # "say it as written" changes nothing, but as a phrase entry it would shadow every reading chosen for one of its words
                # (the name "Tshela Thupa" hid the agent's Tsela and Tupa, which the audio had shown were right)
                known.add(canonical.casefold())
                continue
            kind = {
                "person": "personal_name",
                "place": "place_name",
                "organisation": "organisation_name",
                "organization": "organisation_name",
                "brand": "organisation_name",
            }.get(entity_type, "other")
            generated.append(
                PronunciationEntry(
                    display_text=canonical,
                    spoken_text=canonical,
                    tts_text=pronunciation_tts_text,
                    language=dictionary.language,
                    source="web_research",
                    confidence=pronunciation_confidence,
                    kind=kind,
                    notes=(
                        "Self-supervised, round-trip-verified entity pronunciation "
                        "(no web evidence available)"
                        if str(raw_item.get("correction_mode") or "") == "self_supervised_no_evidence"
                        else "Web-grounded target-locale entity pronunciation",
                        ZU_WEB_RESEARCHED_ORGANISATION_PRONUNCIATION_VERSION,
                        f"pronunciation_mode={pronunciation_mode}",
                        *(
                            (f"pronunciation_language={str(raw_item.get('pronunciation_language')).strip()}",)
                            if str(raw_item.get("pronunciation_language") or "").strip()
                            else ()
                        ),
                        *(
                            (f"pronunciation_ipa={str(raw_item.get('pronunciation_ipa')).strip()}",)
                            if str(raw_item.get("pronunciation_ipa") or "").strip()
                            else ()
                        ),
                        *(f"source_url={value}" for value in source_urls),
                        *(f"pronunciation_url={value}" for value in pronunciation_urls),
                    ),
                )
            )
            known.add(canonical.casefold())
            continue

        # Backward compatibility for pre-v12 research artifacts, which only
        # recorded canonical organisation styling and optional mode rather
        # than a grounded hidden rendering.
        if entity_type not in {"organisation", "organization"}:
            continue
        match = _RESEARCHED_ORGANISATION_LEADING_INITIALISM.fullmatch(canonical)
        if confidence < 0.9 or not source_urls or match is None:
            continue
        initialism = match.group("initialism")
        legacy_pronunciation_urls = tuple(
            str(value).strip() for value in raw_item.get("pronunciation_evidence_urls") or () if str(value).strip()
        )
        if pronunciation_mode in {"acronym", "word_name"}:
            continue
        if len(initialism) > 2 and not (pronunciation_mode == "initialism" and legacy_pronunciation_urls):
            continue
        source_forms = (
            str(raw_item.get("representative_text") or ""),
            *(str(value) for value in raw_item.get("aliases") or ()),
            *(str(item.get("raw_text") or "") for item in raw_item.get("mentions") or () if isinstance(item, Mapping)),
        )
        if not any(re.match(rf"^{re.escape(initialism)}(?:\b|[-\s])", value.strip()) for value in source_forms):
            continue
        generated.append(
            PronunciationEntry(
                display_text=canonical,
                spoken_text=canonical,
                tts_text=f"{_spell_zu_initialism(initialism)}{match.group('tail')}",
                language=dictionary.language,
                source="web_research",
                confidence=confidence,
                kind="organisation_name",
                notes=(
                    "Web-grounded canonical organisation styling",
                    ZU_WEB_RESEARCHED_ORGANISATION_PRONUNCIATION_VERSION,
                    f"character_mode_initialism={initialism}",
                    *(f"source_url={value}" for value in source_urls),
                    *(f"pronunciation_url={value}" for value in legacy_pronunciation_urls),
                ),
            )
        )
        known.add(canonical.casefold())
    if not generated:
        return base
    return base.with_job_overrides(
        base.job_id,
        (*base.job_overrides, *generated),
    )


def build_initialism_ssml_parts(
    tts_text: str,
    *,
    language: str,
) -> tuple[SSMLPart, ...]:
    """Render human-calibrated initialisms without changing visible text."""

    if language.casefold() != "zu-za":
        return ()
    alternatives = "|".join(map(re.escape, sorted(_ZU_CHARACTER_INITIALISMS)))
    fused_prefixes = "|".join(map(re.escape, sorted(_ZU_FUSED_INITIALISM_PREFIXES, key=len, reverse=True)))
    pattern = re.compile(
        rf"(?<!\w)(?P<prefix>{fused_prefixes})?"
        rf"(?P<initialism>{alternatives})(?!\w)",
        re.IGNORECASE | re.UNICODE,
    )
    # Avoid emitting typed parts when plain text is sufficient.
    matches = sorted(
        (
            *pattern.finditer(tts_text),
            *_ZU_REVIEWED_CHARACTER_PHRASE_INITIALISMS.finditer(tts_text),
            *_ZU_REVIEWED_WITNESS_DESIGNATIONS.finditer(tts_text),
        ),
        key=lambda item: item.start(),
    )
    if not matches:
        return ()
    parts: list[SSMLPart] = []
    cursor = 0
    for match in matches:
        if match.start() > cursor:
            parts.append(TextPart(tts_text[cursor : match.start()]))
        prefix = match.groupdict().get("prefix")
        if prefix:
            parts.append(TextPart(prefix))
        parts.append(CharacterPart(match.group("initialism").upper()))
        cursor = match.end()
    if cursor < len(tts_text):
        parts.append(TextPart(tts_text[cursor:]))
    return tuple(parts)


__all__ = [
    "PRONUNCIATION_DICTIONARY_SCHEMA_VERSION",
    "PRONUNCIATION_ENTRY_SCHEMA_VERSION",
    "PRONUNCIATION_KINDS",
    "ZU_CODE_SWITCH_PRONUNCIATION_VERSION",
    "ZU_NATIVE_DATE_PRONUNCIATION_VERSION",
    "ZU_NATIVE_HONORIFIC_PRONUNCIATION_VERSION",
    "ZU_PREFIXED_CARDINAL_VERSION",
    "PronunciationDictionary",
    "PronunciationEntry",
    "PronunciationResult",
    "PronunciationSubstitution",
    "apply_pronunciation_dictionary",
    "build_initialism_ssml_parts",
    "with_web_researched_organisation_pronunciations",
    "expand_initials_for_tts",
    "get_zulu_public_affairs_acronym_registry",
    "normalise_dates_for_tts",
    "normalise_numbers_for_tts",
    "normalize_dates_for_tts",
    "normalize_numbers_for_tts",
    "with_default_organisation_initialisms",
]
