"""Модель шифру Σ = ⟨M, K, C, E, D⟩ зі скінченними абстрактними просторами.

Відкриті тексти, ключі та шифротексти позначаються індексами 0, 1, …, n − 1.
Імовірності зберігаються як ``Fraction``: вхідні дані задані десятковими
дробами, і точна арифметика гарантує, що рівні апостеріорні ймовірності
порівнюються без похибки округлення.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

Distribution = tuple[Fraction, ...]
EncryptionTable = tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class CipherModel:
    """Апріорні розподіли P(M), P(k) і таблиця шифрування ``table[k][m] = E_k(m)``."""

    message_probs: Distribution
    key_probs: Distribution
    table: EncryptionTable

    def __post_init__(self) -> None:
        _check_distribution(self.message_probs, "P(M)")
        _check_distribution(self.key_probs, "P(k)")
        if len(self.table) != self.key_count:
            raise ValueError(
                f"таблиця має {len(self.table)} рядків, а ключів {self.key_count}"
            )
        for key, row in enumerate(self.table):
            if len(row) != self.message_count:
                raise ValueError(
                    f"рядок ключа {key} має {len(row)} стовпців, "
                    f"а відкритих текстів {self.message_count}"
                )
            if any(c < 0 for c in row):
                raise ValueError(f"рядок ключа {key} містить від'ємний індекс шифротексту")
            if len(set(row)) != len(row):
                raise ValueError(f"шифрування на ключі {key} не є ін'єктивним")
        if self.ciphertext_count == 0:
            raise ValueError("таблиця шифрування порожня")

    @property
    def message_count(self) -> int:
        return len(self.message_probs)

    @property
    def key_count(self) -> int:
        return len(self.key_probs)

    @property
    def ciphertext_count(self) -> int:
        """Розмір |C|: шифротексти занумеровані від 0 до найбільшого індексу в таблиці."""
        return 1 + max((c for row in self.table for c in row), default=-1)

    def encrypt(self, key: int, message: int) -> int:
        """Індекс шифротексту E_k(M)."""
        return self.table[key][message]


def load_variant(data_dir: Path, variant: int) -> CipherModel:
    """Читає ``prob_XX.csv`` і ``table_XX.csv`` заданого варіанта."""
    suffix = f"{variant:02d}.csv"
    prob_rows = _read_csv(data_dir / f"prob_{suffix}")
    if len(prob_rows) != 2:
        raise ValueError(f"prob_{suffix}: очікувалось 2 рядки, отримано {len(prob_rows)}")
    message_probs, key_probs = (tuple(Fraction(cell) for cell in row) for row in prob_rows)
    table = tuple(
        tuple(int(cell) for cell in row) for row in _read_csv(data_dir / f"table_{suffix}")
    )
    return CipherModel(message_probs, key_probs, table)


def _read_csv(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [[cell.strip() for cell in row] for row in csv.reader(handle) if row]


def _check_distribution(probs: Distribution, name: str) -> None:
    if not probs:
        raise ValueError(f"{name}: розподіл порожній")
    if any(p < 0 for p in probs):
        raise ValueError(f"{name}: від'ємна ймовірність")
    if sum(probs) != 1:
        raise ValueError(f"{name}: сума ймовірностей {sum(probs)} ≠ 1")
