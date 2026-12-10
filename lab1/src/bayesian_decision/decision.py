"""Оптимальні (баєсівські) вирішуючі функції та їхні середні втрати.

Для P(C) > 0 максимізація P(M | C) за M рівносильна максимізації P(M, C) = P(M | C)·P(C),
тому рішення приймаються за спільним розподілом. Так рішення визначене і для
шифротекстів з P(C) = 0: на них будь-який вибір однаково оптимальний.
"""

from __future__ import annotations

from fractions import Fraction

from .distributions import InducedDistributions

DeterministicDecision = tuple[int, ...]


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
