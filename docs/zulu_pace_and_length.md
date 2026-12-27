# How long OmniVoice speaks, and how fast it sounds (measured 2026-12-25)

One job (cdcb5e0f), one Zulu adapter, mostly one voice sample. Treat the numbers as a strong lead, not a law.

## What the code decides (read from k2-fsa/OmniVoice)

- A generation has a fixed length. With `duration`, the length is that many seconds; without it, text weight
  (letters) times the reference's seconds per weight.
- After generating, silences over 1 s are cut to 1 s, each edge is trimmed to 0.1 s, then 0.1 s of zeros is added back.
- Nothing in the code places words or pauses inside the length. The network does, anew for every seed.

## What had to be measured (108 generations, 12 sentences, 3 lengths, 3 seeds)

| Fact | Figure |
|---|---|
| Sound before the first word | 1.08 s (spread 0.18) |
| Sound after the last word | 0.22 s |
| Asked length minus the sentence | 1.56 s (spread 0.30) |
| Of each extra second asked: to words / to pauses | 0.45 s / 0.36 s |
| Same request, three seeds: word speed differs | 3.4% typical, 6% one time in ten |

## The measure of pace

Fitted on 4,327 phrases of real Zulu speakers (African Next Voices; the licence forbids TTS use of the recordings:
keep the tables on the server).

| What is counted | Typical miss on a phrase |
|---|---|
| Sounds (ng, hl, tsh are one) | 9.0% |
| Letters (what the voice's text weight counts) | 9.3% |
| Syllables (the first word check) | 9.4% |

`phrase seconds = 0.914 x (0.168 - 0.096 x words + 0.107 x sounds - 0.006 x sounds of the last word)`

Ear checks on this measure: two clips the listener called good measured 109% and 110% of normal; a rushed one 118%.
Three clips do not settle where "rushed" starts.

## The length to ask

`words' time = -0.499 + 0.439 x asked + 0.478 x normal time`, so
`asked = (normal time / target - c0 - c2 x normal time) / c1`, and the sentence comes out at `asked - 1.56 s`.

## How well it does

| Test | Result |
|---|---|
| 28 unseen sentences, one generation each, voice service directly | speed within 8%: 93%; length typical miss 2.3% |
| 17 sentences through the tool | length within 5%: 16; speed within 8%: 8, within 12%: 14 of 17 |

**Length is predictable. The split between words and pauses is less so:** the model decides where to pause each time, so
a take that adds a long pause rushes its words and one that skips a pause drags them. Asking for another length does
not fix that.

### Fixing the pauses ourselves did not help (10 sentences, 3 seeds each)

| | Whole sentence | Each phrase on its own, our pauses |
|---|---|---|
| One take within 8% | 90% | 77% |
| One take within 12% | 100% | 90% |
| Best of 3 within 8% | 100% | 90% |

So generate whole sentences. Over all three tests, one take of a whole sentence landed within 8% in 61 of 75 (81%) and
within 12% in 72 of 75 (96%). **Three seeds of each sentence in one request** is the way to near-certainty in one round
(10 of 10 here). The tool does not do that yet: it draws one take after another.

## Which reference clip (one speaker, 6 clips, 10 sentences x 3 seeds each, 32 steps, lengths given)

| Clip | Within 8% / 12% of pace | Like the speaker (voice-matching score) | Loud sound before the first word |
|---|---|---|---|
| A current, 3 s, fluent | 87% / 93% | 0.61 | 30 of 30 takes |
| B same recording, 8 s | 77% / 97% | 0.67 | 30 of 30 |
| C fast, 4 s | 70% / 90% | 0.57 | 19 of 30 |
| D slow, many pauses, 8 s | 83% / 97% | 0.65 | 13 of 30 |
| E approved Zulu take (sentence 19), 7 s | 73% / 83% | 0.62 | none |
| F approved Zulu take (sentence 13), 7 s | 70% / 90% | 0.59 | none |

- With the length given, the clip changes pace little: the differences are within chance for 30 takes.
- The clip's own pauses did not carry over (D did not pause more than A).
- Longer clips scored closer to the speaker. A Zulu take as the clip (a copy of a copy) lost little or nothing.
- A puts about 0.4 s of loud sound before the first word of every take. The sentence tool trims it off, but it uses up
  asked length, so the length figures above (1.08 s before the first word) belong to clip A.
- 32 steps against 64 on the same words and seeds with clip A: within 8% 87% against 90%, same middle pace, seed spread
  5.9 points against 4.2. The default is 64 again (the listener, 2026-12-25: fewer repair runs).
- **The listener's verdict: A is the best, D a good second.** The score ranked B highest, so it is not the ear.

### Randomness off: what decides a sentence's pace (2026-12-25, `scripts/omnivoice_probe.py`)

The model starts with a fully masked block of the asked length and fills it step by step, surest positions first
(`omnivoice.py`, `_generate_iterative`). With `position_temperature` 0 the same input gives the same audio, so one
setting can be changed at a time. Main generation only, 64 steps:

- At the calculator's length, six sentences read 88-108% of the pace.
- The asked length works as a dial: longer makes the words slower (with jumps where a pause appears). On a ladder of
  -1 to +1 s, every one of the six had a point within 3.5% of 99.4%.
- Punctuation, `guidance_scale` 1-4 and `layer_penalty_factor` change little; `t_shift` 1.0 breaks a long sentence.
  Under 8 steps the output is noise.
- Choosing the pauses themselves: `gcp/omnivoice_service/pin_silence.py` (not wired, not deployed, not tried on the
  model).

### Background noise in the choice (added 2026-12-25)

The selection score now charges 0.02 for each dB that a clip's speech is less than 24 dB over its quietest moments, and
the sentence tool warns under 18 dB. In job cdcb5e0f every clip cut from the broadcast reads 16 to 19 dB and clips from
other recordings 24 to 35, so the charge changes neither speaker's pick: it can only choose between clips. The warning
fires for the reporter's clip (16.6, heard as noisy) and not for Mashaba's (18.9, the listener's best). Both limits rest
on those few points. A clip with no pause in it can read lower than it is.

## Tools

- `python -m mathula_tv.zulu_pace phrases --aligned ...` and `voice --results ...` fit the two tables
  (`working/resources/zulu_phrase_model.json`, `voice_fill_model.json`).
- `python -m mathula_tv.sentence_dub plan NAME` shows, before any voice is used, each sentence's length and how much
  of its words has to go.
