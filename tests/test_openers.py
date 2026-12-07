from mathula_tv import openers


def test_the_lead_in_of_the_english_is_the_words_before_its_first_comma():
    assert openers.lead_in("Well, I can only speak for our party") == "Well"
    assert openers.lead_in("You know , it is steady.") == "You know"
    assert openers.lead_in("I can only speak, and that is all") is None            # four words before the comma are not a lead-in
    assert openers.lead_in("Well") is None


def test_a_filler_lead_in_is_a_reminder_and_one_that_carries_content_or_none_is_left_alone():
    shown = openers.check("Well, I can only speak for our party")
    assert shown["flag"] == "english_opens_with_a_filler" and shown["english_opens_with"] == "Well," and "phela" in shown["note"]
    assert openers.check("You know, it is steady.") and openers.check("I mean, it is stable.")
    assert openers.check("No, I cannot speak for them.") is None                      # a No carries content
    assert openers.check("Mr Speaker, the House is divided.") is None                 # an address does too
    assert openers.check("I can only speak for our party.") is None
