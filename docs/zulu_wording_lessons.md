# Zulu wording and delivery lessons

Lessons from the listener's verdicts. Each says what it rests on. The listener judges by ear; a check by a model or a corpus count never overrides that.

## How we work now (2026-12-26)

Current practice. Older sections below say how each point was found.

**Wording**

1. Fit a sentence by its construction. If it needs more time than its words weigh, restore something the speaker said or cut; never ask the voice for more time, and never stretch with punctuation.
2. Never drop a figure or the story's key name to make a sentence fit.
3. Keep at most one English name in a sentence where the story allows, and point to the others together ("ngalawo mahhotela ase-Sandton"). The listener heard "kuthiwani" in a white accent in a sentence with several.
4. Reorder neighbouring words that sound alike ("ugesi namanzi", not "amanzi nogesi").
5. A yes/no question opens with "Ingabe"; name or point to people before a word that depends on them; statement, question and reason are each their own short sentence.
6. "xenophobia" reaches the voice as "zenophobia", with the English tag. The code does this; write the word normally.

**The full dub (2026-12-27)**

- It now uses the per-sentence path's settings: every sentence asked for its natural-Zulu length, one sentence a generation, up to 8 takes while one is off pace (more than 8%), has a break inside a word or a swallowed word, nothing after "." or "?", mix reach 0.1 s, one background (`natural_pace.py`, `OMNIVOICE_NATURAL_PACE`, `OMNIVOICE_ONE_BACKGROUND`, both on in the dub service).
- A clip that says a word twice in a row counts against it as a reference (job 48246d26: a stuttering clip gave 122-136% of natural).
- A number the recogniser wrote in digits and restoration swapped is put back (`restored_numbers.py`).

**Writer checks (2026-12-27)**

From four videos read by hand (`writer_qc_2026_12_27.md`); the listener has not judged these points.

- The agent is told to name who the clip is about in the first sentence, to drop English frame phrases ("that on its own"), and to keep the act and strength the speaker said (a recall is not an expulsion).
- Every submit shows a full stop where the speaker's sentence carries on into the next unit, and a phrase said three times or more (`script_checks.py`).
- After the dub, `meaning_read.py` reads the shipped Zulu against the English and returns `meaning_notes`. It reports only. It misses faults, so an empty list does not mean the script is clean.

**Voice and timing (per-sentence path)**

- Natural Zulu pace (100%), 64 steps, best of 8 takes a sentence.
- When most sentences of one speaker come out fast, test the reference clips before rewording: two sentences, four clips, three takes each (job 9863fa63: 10 of 22 sentences fitted with one clip, 21 of 22 with another; the slow one had less silence inside phrases).
- A sentence may end up to 0.3 s into the next one's space; more than 1 s of silence while the speaker talks is a defect.
- One steady background under the whole video, each voice cleared of its reference clip's noise (chosen by ear).
- A name mixed in from its English-tagged draw takes at most 0.1 s of the Zulu word beside it (`sentence_dub.MIX_REACH_S`).

**The ear decides.** Measurements narrow what to listen to; they never overrule the listener.

## The approved sentence (2026-12-25, job cdcb5e0f, sentence 1, `_v2_q3`)

The listener's own wording, "very good", voiced at 64 steps, best of 8 takes (102% of natural pace, no pause inside a sentence):

> Meya Mashaba, ninqamulele i-consulate yase-Nigeria ugesi namanzi ngezikweletu. Ingabe usukhulumile nabo? Ngoba namanje abakaxhunywa.

"Mayor Mashaba, you have cut off the Nigerian consulate's electricity and water over debts. Have you spoken to them? Because they are still not reconnected."

| Word | Parts (ZulMorph, read by hand where its first reading is wrong) | Meaning |
|---|---|---|
| Meya | loanword, not in the analyser | Mayor |
| ninqamulele | ni (you, plural) + nqamul (cut) + el (to someone's loss) + e (done) | you have cut off (them) |
| i-consulate yase-Nigeria | i + English word; ya-se-Nigeria (of Nigeria, class 9) | the Nigerian consulate |
| ugesi | class 1a noun | electricity |
| namanzi | na (and) + amanzi (class 6) | and water |
| ngezikweletu | nga (over, because of) + izikweletu (class 8) | over debts |
| Ingabe | question word | (opens a yes/no question) |
| usukhulumile | u (you, singular) + se (already) + khulum (speak) + ile (done) | have you spoken |
| nabo | na (with) + bo (them, people) | with them |
| Ngoba | conjunction (the analyser reads it wrongly as a noun) | because |
| namanje | na (even) + manje (now) | even now, still |
| abakaxhunywa | a (not) + ba (they) + ka (yet) + xhum (connect) + w (passive) | they have not been connected |

The system's grammar reviewer (gemini-3.8-flash) raised nothing on this sentence, nor on the version ending "ngoba baya-kweleta. ... Ngoba abakaxhunywa."

## Wording

1. **Open a yes/no question with "Ingabe".** The voice raises only the last word for "?" (measured, below), so the words must say it is a question.
2. **Name or point to people before a word that depends on them.** "Ingabe usukhulumile nabo? Ngoba namanje abakaxhunywa": "nabo" gives "they" someone to mean. The earlier order "namanje abakaxhunywa, usukhulumile nabo?" started with a "they" that had nobody to refer to.
3. **Statement, then question, then reason, each its own short sentence.** Not a reason packed in front of the question with a comma.
4. **An institution may be "they" when its people are meant** (i-consulate is class 9; "nabo" and "aba-" point at the people in it).
5. **"You" may move from plural to singular** when it moves from an office to a person ("ninqamulele" the city, "usukhulumile" the mayor). This was flagged as a fault by the assistant; the listener kept it and the reviewer did not flag it.
6. **A long inflected form missing from the text corpora is not an error.** None of "ninqamulele", "usukhulumile", "abakaxhunywa" occurs in them.
7. **"ngezikweletu" is accepted for "over debts".** "ngenxa yezikweletu" is the more explicit "because of debts"; both are in real news.

## Flow from one sentence into the next

The listener on the same version: sentence 1 flows into sentence 2 ("Bekunezinye izindlela; abanye bathi yi-xenophobia.") "without feeling like 2 separate generations". They were separate: sentence 2 had no lead-in and was voiced before sentence 1 had its new wording. What the two share:

- **The wording hands over.** Sentence 1 ends on a reason ("Ngoba namanje abakaxhunywa"), and sentence 2 takes up the other side ("there were other ways").
- **The same voice clip,** near the same pace (102% and 98% of natural) and level (within 0.2 dB), with a 0.5 s pause.

Which of these matters most has not been tested one at a time.

## Sentence construction and pacing (the listener's theory)

The listener: much of the rushing and sluggishness comes from how a sentence is built for the voice. Sentence 1 at 64 steps, eight takes a wording; the opening clause ("Meya Mashaba, ... ngezikweletu.") is the same or nearly so in all three:

| Wording | Takes pausing at "yase-Nigeria \| ugesi" | Takes with any pause inside a sentence | Middle pace (range) |
|---|---|---|---|
| old ("namanje abakaxhunywa, usukhulumile nabo?") | 8 of 8 | 8 of 8 | 110% (104-122) |
| A (question, then reason) | 4 of 8 | 5 of 8 | 109% (100-118) |
| B (same, shorter) | 1 of 8 | 4 of 8 | 108% (102-112) |

- **Pauses: supported.** What comes later in the text changes where the voice pauses earlier in it.
- **Pace: not shown.** The middle moved 2 points, while takes of one wording differ by 10 to 19.
- **Untested reason:** more full stops may give the voice right places to spend time, so it breaks fewer phrases. The wordings also differ in length and words.

## Where the voice pauses (2026-12-26, 460 takes of this job)

| Gap between two words | Takes that paused there (0.2 s or more) |
|---|---|
| after punctuation | 88% |
| no punctuation: after an English word, before a Zulu one | 61% (109 of 178) |
| no punctuation: before an English word, after a Zulu one | 10% |
| no punctuation: between two Zulu words | 8% |
| no punctuation: between two English words | 6% |

Examples that pause often: "yase-Nigeria | ugesi", "Water | futhi", "rand | izobe", "ne-Radisson | sisola".

**Tested on sentence 1 (8 takes each, 64 steps): the English word is NOT the cause there.**

| Wording | Paused in that spot | Takes with any unasked pause |
|---|---|---|
| "…yase-Nigeria \| ugesi…" (approved A) | 4 of 8 | 5 of 8 |
| "…yaseZimbabwe \| ugesi…" (Zulu-said name, same spot; test only) | 5 of 8 | 6 of 8 |
| "…ugesi namanzi ngezikweletu e-consulate yase-Nigeria." (English moved to the end) | spot gone; pauses showed up at other phrase joins | 5 of 8 |

So the pause belongs to the spot, a join between two phrases, and moving the English word does not remove the breath. Do not write around English words to avoid pauses. The 61% above is most likely English words often ending a phrase (not tested at other spots).

**Previewing pauses from the model's attention was tried and dropped** (server probe, 10 new sentences): after 9 of 32 rounds it found 6 of the 13 unpunctuated pauses with 7 false alarms, and costs more time than a real take.

## Sentence 3: commas and full stops (2026-12-26, 8 takes each, 64 steps)

A 19 s sentence in a 19.1 s slot. Measured only; the listener has not judged these yet.

| Wording | Take chosen: pauses the text does not ask for | Note |
|---|---|---|
| as it was | 2 (laseGoli\|kubizwa 0.64 s, kukhona\|ukwephulwa 0.22 s) | |
| listener's comma: "kumele siyigqugquzele, ngoba" | 3 | pause at the comma in 7 of 8 takes (was 4 of 8) |
| four sentences, same words | 4 | 5 of 8 takes too long for the slot; pace 90-111% |
| four sentences, "Uma kuthiwa yi-xenophobia lokho..." | 2 | every take pauses at "kuthiwa \| yi-xenophobia", up to 1.2 s |

- **"Not asked for" is not the same as wrong.** "laseGoli | kubizwa" is the join between a long subject ("what we did as the City of Johannesburg") and its verb ("is called"), a natural place to breathe. It was wrongly treated as a fault.
- **Splitting a long sentence did not reduce unasked pauses here**, unlike what sentence 1 suggested.
- **A comma makes a pause the voice already takes more reliable.** It does not remove pauses elsewhere. Sentence 4, "kwa-Rand Water, futhi": paused 8 of 8 with or without it.

## Delivery, measured the same day

- **"?" changes only the last word** (about 2.4 semitones higher, the second-to-last syllable about 10% shorter). "na", "Ingabe", "??", stronger guidance and the [question-en] tag change nothing before it. The reference clip sets the pitch of the whole sentence.
- **Word-to-word unevenness is normal.** SABC newsreaders vary more than the dub does (41% of words outside 83-118% of the sentence's own pace, against 28%), and speak about 25% faster than free conversation.
- **To judge one word,** compare it with real words of the same number of sounds, not with the phrase model.
- **32 or 64 steps:** no clear gain from 64 by measurement. The listener asked for 64 after hearing distortion on a 32-step test; 64 is the code's default since 2026-12-26.
- **Possible source of distortion after generation:** the sentence build raises each take about 9 dB and a fast limiter takes up to 5 dB off the peaks. Not yet confirmed by ear.
