"""Оптимальні (баєсівські) вирішуючі функції та їхні середні втрати.

Для P(C) > 0 максимізація P(M | C) за M рівносильна максимізації P(M, C) = P(M | C)·P(C),
тому рішення приймаються за спільним розподілом. Так рішення визначене і для
шифротекстів з P(C) = 0: на них будь-який вибір однаково оптимальний.
"""

from __future__ import annotations

import random
from fractions import Fraction

from .distributions import InducedDistributions, Matrix
from .model import CipherModel

DeterministicDecision = tuple[int, ...]
StochasticDecision = Matrix


def bayes_deterministic(dist: InducedDistributions) -> DeterministicDecision:
    """δ_B(C) = argmax_M P(M | C); з кількох максимумів обирається найменший індекс M."""
    return tuple(max(range(len(row)), key=row.__getitem__) for row in dist.joint)


def deterministic_loss(decision: DeterministicDecision, dist: InducedDistributions) -> Fraction:
    """Середні втрати l_δ = Σ_M Σ_C P(M, C)·L_δ(M, C), де L_δ(M, C) = [δ(C) ≠ M]."""
    return sum(
        (
            p
            for c, row in enumerate(dist.joint)
            for m, p in enumerate(row)
            if decision[c] != m
        ),
        Fraction(0),
    )


def prior_guess(model: CipherModel) -> DeterministicDecision:
    """Базова лінія без аналізу шифротексту: завжди найімовірніший апріорі відкритий текст."""
    best = max(range(model.message_count), key=model.message_probs.__getitem__)
    return (best,) * model.ciphertext_count


def bayes_stochastic(dist: InducedDistributions) -> StochasticDecision:
    """δ_S(C, M) рівномірно розподіляє ймовірність між усіма M, на яких досягається max P(M | C).

    За твердженням 3 оптимальна будь-яка стохастична функція з носієм рядка в множині
    максимумів; рівномірний розподіл — симетричний вибір, що не надає переваги жодному M.
    """
    decision = []
    for row in dist.joint:
        best = max(row)
        winners = sum(1 for p in row if p == best)
        decision.append(tuple(Fraction(1, winners) if p == best else Fraction(0) for p in row))
    return tuple(decision)


def stochastic_loss(decision: StochasticDecision, dist: InducedDistributions) -> Fraction:
    """Середні втрати l_δ = Σ_M Σ_C P(M, C)·L_δ(M, C), де L_δ(M, C) = Σ_{M' ≠ M} δ(C, M')."""
    return sum(
        (
            p * (sum(decision[c]) - decision[c][m])
            for c, row in enumerate(dist.joint)
            for m, p in enumerate(row)
        ),
        Fraction(0),
    )


def as_stochastic(decision: DeterministicDecision, message_count: int) -> StochasticDecision:
    """Детерміністична функція як стохастична: одна одиниця в кожному рядку."""
    return tuple(
        tuple(Fraction(int(m == chosen)) for m in range(message_count)) for chosen in decision
    )


def decide(decision: StochasticDecision, ciphertext: int, rng: random.Random) -> int:
    """Прийняття рішення: реалізація випадкової величини з розподілом p_i = δ_S(C, M_i)."""
    row = decision[ciphertext]
    return rng.choices(range(len(row)), weights=row)[0]
