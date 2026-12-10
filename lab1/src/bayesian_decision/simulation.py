"""Моделювання перехоплень: оцінка частоти помилок вирішуючої функції методом Монте-Карло."""

from __future__ import annotations

import random

from .decision import StochasticDecision, decide
from .model import CipherModel


def simulate_error_rate(
    model: CipherModel, decision: StochasticDecision, trials: int, rng: random.Random
) -> float:
    """Частка помилкових рішень, коли M ~ P(M) і k ~ P(k) обираються незалежно."""
    messages = rng.choices(range(model.message_count), weights=model.message_probs, k=trials)
    keys = rng.choices(range(model.key_count), weights=model.key_probs, k=trials)
    errors = sum(
        decide(decision, model.encrypt(key, message), rng) != message
        for message, key in zip(messages, keys)
    )
    return errors / trials
