"""Розподіли, індуковані моделлю шифру: P(M, C), P(C) і P(M | C).

Усі матриці індексуються як ``[c][m]``: рядок відповідає шифротексту,
стовпець — відкритому тексту, як у матричному поданні вирішуючої функції.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .model import CipherModel, Distribution

Matrix = tuple[tuple[Fraction, ...], ...]


@dataclass(frozen=True)
class InducedDistributions:
    """``joint[c][m] = P(M, C)``, ``ciphertext[c] = P(C)``, ``posterior[c][m] = P(M | C)``.

    P(C) = Σ_M P(M, C), що рівносильно сумі P(M)·P(k) за всіма парами з E_k(M) = C.

    Для шифротексту з P(C) = 0 умовний розподіл не визначений: ``posterior[c]`` є ``None``.
    """

    joint: Matrix
    ciphertext: Distribution
    posterior: tuple[Distribution | None, ...]


def compute_distributions(model: CipherModel) -> InducedDistributions:
    joint = joint_message_ciphertext(model)
    ciphertext = tuple(sum(row, Fraction(0)) for row in joint)
    posterior = tuple(
        tuple(p / p_c for p in row) if p_c > 0 else None
        for row, p_c in zip(joint, ciphertext)
    )
    return InducedDistributions(joint, ciphertext, posterior)


def joint_message_ciphertext(model: CipherModel) -> Matrix:
    """P(M, C) = Σ P(M)·P(k) за всіма k, для яких E_k(M) = C."""
    joint = [[Fraction(0)] * model.message_count for _ in range(model.ciphertext_count)]
    for key, p_key in enumerate(model.key_probs):
        for message, p_message in enumerate(model.message_probs):
            joint[model.encrypt(key, message)][message] += p_message * p_key
    return tuple(map(tuple, joint))

