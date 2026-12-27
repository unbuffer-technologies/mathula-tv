"""The voice kept warm for the length of a dub.

A copy of the voice that has had no request for a while is shut down by Cloud Run, and waking one takes minutes.  The copies are held (omnivoice_scale) only while the writer runs, so the stages around it
met a cold voice, and the writer waited for it at the start (job 65015389: 304 s).  ``KeepVoiceWarm`` is a thread beside the pipeline: one ``/v1/warm`` request (no GPU) to each copy at once, then once
every ``interval`` until the dub ends.  Its messages go to stderr: the service's stdout carries its protocol.
"""
from __future__ import annotations

import os
import sys
import threading
from typing import Any, Callable, Mapping

INTERVAL_S = 240.0          # well inside the time Cloud Run lets an instance idle (at most 15 minutes, with no promise of all of it); OMNIVOICE_KEEPALIVE_S, 0 switches it off


def interval_s(env: Mapping[str, str]) -> float:
    try:
        return max(0.0, float(str(env.get("OMNIVOICE_KEEPALIVE_S") or INTERVAL_S)))
    except ValueError:
        return INTERVAL_S


def ping(env: Mapping[str, str], copies: int, *, client_factory: Callable[[str], Any] | None = None) -> list[str]:
    """One request to each of ``copies`` copies, spread over the services; the ids of the copies that answered."""
    from . import omnivoice_scale as sc

    if client_factory is None:
        from .omnivoice_tts import OmniVoiceClient as client_factory
    services = [str(env.get("OMNIVOICE_URL") or "").strip()] + sc.extra_urls(env)
    shares = sc.split(copies, len(services)) if len(services) > 1 else [copies]
    seen: list[str] = []
    for url, share in zip(services, shares):
        if url and share > 0:
            seen += client_factory(url).warm(share, hold_s=1.0 if share > 1 else 0.0, patience_s=240.0)          # a second held, so that requests sent together reach different copies
    return seen


class KeepVoiceWarm:
    """``with KeepVoiceWarm(env, copies):`` pings the voice until the block ends.  Nothing to do without OMNIVOICE_URL or with the interval at 0; a ping that fails is said and tried again next time."""

    def __init__(self, env: Mapping[str, str], copies: Callable[[], int], *, ping_once: Callable[[Mapping[str, str], int], list[str]] = ping) -> None:
        self.env, self.copies, self.ping_once = dict(env), copies, ping_once
        self.every = interval_s(self.env) if str(self.env.get("OMNIVOICE_URL") or "").strip() else 0.0
        self._done = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        for key, value in self.env.items():          # the credentials and the services are named in the pipeline's environment, not always in this process's
            if key.startswith(("OMNIVOICE_", "GOOGLE_")):
                os.environ.setdefault(key, value)
        while not self._done.is_set():
            try:
                wanted = max(1, int(self.copies()))
                seen = self.ping_once(self.env, wanted)
                if not seen:
                    print(f"[voice] keep-warm: no copy answered (asked {wanted})", file=sys.stderr, flush=True)
            except Exception as exc:          # noqa: BLE001 - keeping the voice warm saves time; it never stops a dub
                print(f"[voice] keep-warm failed: {type(exc).__name__}: {str(exc)[:160]}", file=sys.stderr, flush=True)
            self._done.wait(self.every)

    def __enter__(self) -> "KeepVoiceWarm":
        if self.every > 0:
            self._thread = threading.Thread(target=self._run, name="voice-keepalive", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._done.set()          # not joined: a ping still waiting for a cold copy must not hold up the answer
