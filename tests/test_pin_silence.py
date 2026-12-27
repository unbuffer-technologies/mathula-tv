import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

spec = importlib.util.spec_from_file_location("pin_silence", Path(__file__).resolve().parents[1] / "gcp" / "omnivoice_service" / "pin_silence.py")
pin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pin)

MASK = 1024


class _Tokenizer:
    class config:
        frame_rate = 25


class _Model:
    """The two parts of OmniVoice the hook touches, and its filling loop in small."""
    audio_tokenizer = _Tokenizer

    def _predict_tokens_with_scoring(self, c_logits, u_logits, gen_config):
        return torch.randint(0, 100, c_logits.shape[:3]), torch.rand(c_logits.shape[:3])

    def fill(self, frames, codebooks=8, steps=4):
        tokens = torch.full((1, codebooks, frames), MASK)
        order = []
        k = codebooks * frames // steps
        for _ in range(steps):
            logits = torch.zeros(1, codebooks, frames, 4)
            guess, sure = self._predict_tokens_with_scoring(logits, logits, None)
            sure = sure - torch.arange(codebooks).view(1, -1, 1) * 5.0
            sure.masked_fill_(tokens != MASK, float("-inf"))
            _, chosen = torch.topk(sure.flatten(), k)
            tokens.view(-1)[chosen] = guess.flatten()[chosen]
            order.append(tokens.clone())
        return tokens, order


def test_the_chosen_stretch_is_silence_and_is_filled_first():
    model, codes = _Model(), torch.arange(8) + 500
    with pin.pinned_silence(model, [(1.0, 0.4)], codes):
        tokens, order = model.fill(frames=100)
    assert torch.equal(tokens[0, :, 25:35], codes.view(-1, 1).expand(8, 10))
    assert torch.equal(order[0][0, :, 25:35], codes.view(-1, 1).expand(8, 10))          # in the first step, before any word
    assert not (tokens == MASK).any()
    assert not (tokens[0, :, :25] >= 500).any() and not (tokens[0, :, 35:] >= 500).any()


def test_the_model_is_itself_again_afterwards():
    model = _Model()
    with pin.pinned_silence(model, [(0.0, 1.0)], torch.arange(8) + 500):
        pass
    tokens, _ = model.fill(frames=50)
    assert not (tokens >= 500).any()
    assert "_predict_tokens_with_scoring" not in vars(model)


def test_a_stretch_outside_the_block_is_cut_off():
    assert pin.frames_of([(-1.0, 1.5), (3.8, 1.0), (9.0, 1.0)], 25, 100) == [(0, 12), (95, 100)]
