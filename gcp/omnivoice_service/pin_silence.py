"""Silences the caller chooses, inside one generation.  NOT WIRED INTO app.py AND NOT DEPLOYED (2026-12-25): written to be tried, its effect on real audio is unknown.

OmniVoice starts with a block of audio frames that are all masked, and at each step fills the positions it is surest of (omnivoice/models/omnivoice.py, _generate_iterative).  Nothing in its public API marks a
position as silence.  But every position's token and sureness come from one method, _predict_tokens_with_scoring(c_logits, u_logits, gen_config) -> (tokens, sureness), each (1, codebooks, frames).  Overriding
both for the frames of a wanted pause (the tokenizer's silence, sureness above anything real) makes those frames the first ones filled; the words then have to go around them.  The loop itself is untouched.

Two things to know before believing a result:
- the model's own post-processing cuts every silence longer than 0.5 s (and 0.1 s at the ends): pass postprocess_output=False with it, or keep pauses at or under 0.5 s;
- the codes of silence are read from the tokenizer by encoding digital zeros; the shape assumed (batch, codebooks, frames) has not been checked against the installed model.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Sequence

SURE = 1e9          # above any log-probability, also after the layer penalty


def silence_codes(model, seconds: float = 1.0):
    """The tokenizer's codes for silence, one a codebook: the middle frame of a second of zeros."""
    import torch

    wave = torch.zeros(1, 1, int(seconds * model.sampling_rate), device=model.audio_tokenizer.device)
    codes = model.audio_tokenizer.encode(wave).audio_codes          # (batch, codebooks, frames)
    return codes[0, :, codes.shape[-1] // 2]


def frames_of(stretches: Sequence[tuple[float, float]], rate: float, frames: int) -> list[tuple[int, int]]:
    """[(start_s, length_s)] as [(first frame, one past the last)] inside a block of ``frames``; what falls outside is cut off."""
    out = []
    for start, length in stretches:
        a, b = max(0, int(round(start * rate))), min(frames, int(round((start + length) * rate)))
        if b > a:
            out.append((a, b))
    return out


@contextmanager
def pinned_silence(model, stretches: Sequence[tuple[float, float]], codes) -> Iterator[None]:
    """While inside: every generation of ``model`` has silence at ``stretches`` (seconds from the start of the generated block).  One generation at a time (the service holds its GPU lock)."""
    rate = model.audio_tokenizer.config.frame_rate
    real = model._predict_tokens_with_scoring

    def predict(c_logits, u_logits, gen_config):
        tokens, sureness = real(c_logits, u_logits, gen_config)
        for a, b in frames_of(stretches, rate, tokens.shape[-1]):
            tokens[..., a:b] = codes.to(tokens.device).view(-1, 1)
            sureness[..., a:b] = SURE
        return tokens, sureness

    model._predict_tokens_with_scoring = predict
    try:
        yield
    finally:
        del model._predict_tokens_with_scoring          # the instance attribute goes; the class's own method is back
