import time

from mathula_tv import voice_keepalive as vk


def test_the_voice_is_pinged_at_once_and_again_until_the_dub_ends():
    asked: list = []

    def ping(env, copies):
        asked.append(copies)
        if len(asked) == 2:
            raise RuntimeError("no credentials")          # a failed ping is tried again, never raised into the dub
        return ["a"]

    with vk.KeepVoiceWarm({"OMNIVOICE_URL": "https://voice.example", "OMNIVOICE_KEEPALIVE_S": "0.02"}, lambda: 4, ping_once=ping):
        time.sleep(0.3)
    count = len(asked)
    assert count >= 3 and set(asked) == {4}
    time.sleep(0.15)
    assert len(asked) <= count + 1          # stopped with the block


def test_nothing_is_pinged_without_a_voice_service_or_when_switched_off():
    for env in ({}, {"OMNIVOICE_URL": "https://voice.example", "OMNIVOICE_KEEPALIVE_S": "0"}):
        with vk.KeepVoiceWarm(env, lambda: 1, ping_once=lambda *a: (_ for _ in ()).throw(AssertionError("pinged"))) as keeper:
            assert keeper._thread is None


def test_copies_are_spread_over_the_services():
    asked: list = []

    class Client:
        def __init__(self, url):
            self.url = url

        def warm(self, copies, **kw):
            asked.append((self.url, copies, kw["hold_s"]))
            return [self.url]

    env = {"OMNIVOICE_URL": "https://one.example", "OMNIVOICE_EXTRA_SERVICES": "p/r/s=https://two.example"}
    assert vk.ping(env, 3, client_factory=Client) == ["https://one.example", "https://two.example"]
    assert asked == [("https://one.example", 2, 1.0), ("https://two.example", 1, 0.0)]
