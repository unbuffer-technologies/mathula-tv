"""A request of more audio than the service can return in one reply is cut into several and put together again."""
import numpy as np

from mathula_tv import omnivoice_cache as oc
from mathula_tv import omnivoice_tts as ot

RATE = 24000


def _client(monkeypatch, asked, parallel=1):
    client = ot.OmniVoiceClient("http://voice.invalid")
    client.parallel = parallel

    def remote(**ask):
        asked.append(list(ask["spans"]))
        parts = [np.full(RATE // 10 * int(text.split()[0]), 100, dtype=np.int16) for text in ask["spans"]]
        return oc.assemble(parts, RATE, [0] * (len(parts) - 1), None, 1.0)

    monkeypatch.setattr(client, "_remote", remote)
    return client


def _ask(spans):
    return dict(spans=spans, gaps_ms=[400] * (len(spans) - 1), reference=None, durations_s=None, speed=1.0, lora=True, align=False, languages=None, generation=None, seeds=None)


def test_a_long_request_is_cut_into_replies_that_fit(monkeypatch):
    asked: list = []
    spans = [f"{k % 9 + 1} " + "amagama " * 30 for k in range(60)]          # about 25 s each, 25 minutes in all
    reply = _client(monkeypatch, asked)._dispatch(**_ask(spans))

    assert len(asked) > 1
    assert all(sum(ot._reply_seconds(_ask(share))) <= ot.REQUEST_MAX_S + 30 for share in asked)
    assert sorted(s for share in asked for s in share) == sorted(spans)
    parts, rate = oc.split_reply(reply)
    assert rate == RATE
    wanted = [RATE // 10 * (k % 9 + 1) for k in range(60)]
    assert all(abs(len(p) - n) <= 1 for p, n in zip(parts, wanted)) and len(parts) == 60          # every span back in its own place (a sample of rounding where it is cut)


def test_a_short_request_goes_as_one(monkeypatch):
    asked: list = []
    _client(monkeypatch, asked)._dispatch(**_ask(["1 sawubona", "2 unjani"]))

    assert asked == [["1 sawubona", "2 unjani"]]
