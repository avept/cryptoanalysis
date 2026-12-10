"""Генерація LaTeX-таблиць (оточення ``tabular`` з booktabs) для звіту.

Підписи і плаваючі оточення задаються у звіті; тут формуються лише тіла таблиць.
Індекси відкритих текстів, ключів і шифротекстів починаються з нуля, як у вхідних даних.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

from .decision import DeterministicDecision, StochasticDecision
from .distributions import InducedDistributions
from .model import CipherModel, EncryptionTable

DECIMALS = 4
VECTOR_CHUNK = 10
STOCHASTIC_COLUMN_WIDTH = "1.3em"
_GRAY_ZERO = r"\textcolor{gray}{0}"


def probability_vectors(rows: Sequence[tuple[str, Sequence[Fraction]]]) -> str:
    """Розподіли однієї довжини; значення в точному десятковому записі, де він короткий."""
    return _vector_table([(label, [_compact(p) for p in values]) for label, values in rows])


def encryption_table(table: EncryptionTable) -> str:
    """Таблиця шифрування: рядок — ключ k_i, стовпець — відкритий текст M_j, значення — h у C_h."""
    header = [r"$k \backslash M$", *map(str, range(len(table[0])))]
    body = [[str(key), *map(str, row)] for key, row in enumerate(table)]
    return _tabular("r|" + "r" * len(table[0]), header, _rows(body))


def posterior_table(dist: InducedDistributions) -> str:
    """P(M | C): рядок — шифротекст, стовпець — відкритий текст; максимуми рядків жирним.

    Ненульові значення округлено до ``DECIMALS`` знаків, нулі показано сірим.
    """
    message_count = len(dist.joint[0])
    body = []
    for c, row in enumerate(dist.posterior):
        if row is None:
            body.append([str(c), *["---"] * message_count])
            continue
        best = max(row)
        body.append([str(c), *(_emphasise(_posterior_cell(p), p == best) for p in row)])
    header = [r"$C \backslash M$", *map(str, range(message_count))]
    return _tabular("r|" + "c" * message_count, header, _rows(body))


def deterministic_table(decision: DeterministicDecision, dist: InducedDistributions) -> str:
    """δ_D(C) для кожного шифротексту разом з досягнутим значенням P(δ_D(C) | C)."""
    confidence = [
        _rounded(row[m]) if row is not None else "---" for m, row in zip(decision, dist.posterior)
    ]
    return _vector_table(
        [
            (r"$\delta_D(C_i)$", [str(m) for m in decision]),
            (r"$P(\delta_D(C_i) \mid C_i)$", confidence),
        ]
    )


def stochastic_table(decision: StochasticDecision) -> str:
    """Матриця δ_S(C, M) з точними дробами; нулі показано сірим."""
    message_count = len(decision[0])
    body = [[str(c), *map(_fraction_cell, row)] for c, row in enumerate(decision)]
    header = [r"$C \backslash M$", *map(str, range(message_count))]
    colspec = "r|" + rf"*{{{message_count}}}{{w{{c}}{{{STOCHASTIC_COLUMN_WIDTH}}}}}"
    return _tabular(colspec, header, _rows(body))


def losses_table(entries: Sequence[tuple[str, Fraction, float]]) -> str:
    """Підсумок: назва функції, точні середні втрати, десятковий запис, емпірична частота помилок."""
    header = ["Вирішуюча функція", "$l_\\delta$ (точно)", "$l_\\delta$", "Частота помилок"]
    body = [
        [name, f"${_slash_fraction(loss)}$", _rounded(loss), f"{observed:.{DECIMALS}f}"]
        for name, loss, observed in entries
    ]
    return _tabular("lccc", header, _rows(body))


def input_probabilities(model: CipherModel) -> str:
    return probability_vectors([("$P(M_i)$", model.message_probs), ("$P(k_i)$", model.key_probs)])


def _vector_table(rows: Sequence[tuple[str, Sequence[str]]]) -> str:
    """Рядки однієї довжини, розбиті на блоки по ``VECTOR_CHUNK`` стовпців з рядком індексів."""
    length = len(rows[0][1])
    blocks = []
    for start in range(0, length, VECTOR_CHUNK):
        indices = range(start, min(start + VECTOR_CHUNK, length))
        lines = [_row(["$i$", *map(str, indices)])]
        lines += [_row([label, *(cells[i] for i in indices)]) for label, cells in rows]
        blocks.append("\n".join(lines))
    return _tabular("l" + "c" * VECTOR_CHUNK, None, "\n\\midrule\n".join(blocks))


def _tabular(colspec: str, header: Sequence[str] | None, body: str) -> str:
    lines = [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule"]
    if header is not None:
        lines += [_row(header), r"\midrule"]
    lines += [body, r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def _rows(rows: Sequence[Sequence[str]]) -> str:
    return "\n".join(_row(cells) for cells in rows)


def _row(cells: Sequence[str]) -> str:
    return " & ".join(cells) + r" \\"


def _compact(value: Fraction) -> str:
    """Точний десятковий запис, якщо він не довший за ``DECIMALS`` знаків, інакше округлення."""
    if (value * 10**DECIMALS).denominator == 1:
        return f"{float(value):.{DECIMALS}f}".rstrip("0").rstrip(".")
    return _rounded(value)


def _rounded(value: Fraction) -> str:
    return f"{float(value):.{DECIMALS}f}"


def _posterior_cell(value: Fraction) -> str:
    return _GRAY_ZERO if value == 0 else _rounded(value)


def _emphasise(text: str, condition: bool) -> str:
    return rf"\textbf{{{text}}}" if condition else text


def _fraction_cell(value: Fraction) -> str:
    return _GRAY_ZERO if value == 0 else f"${_slash_fraction(value)}$"


def _slash_fraction(value: Fraction) -> str:
    return str(value)
