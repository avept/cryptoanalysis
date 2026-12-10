"""Розрахунок вирішуючих функцій для варіанта і збереження результатів у CSV та LaTeX.

Запуск з каталогу ``lab1``: ``python -m bayesian_decision``.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from . import latex
from .decision import (
    StochasticDecision,
    as_stochastic,
    bayes_deterministic,
    bayes_stochastic,
    deterministic_loss,
    prior_guess,
    stochastic_loss,
)
from .distributions import compute_distributions
from .model import load_variant
from .simulation import simulate_error_rate


@dataclass(frozen=True)
class Candidate:
    """Вирішуюча функція для порівняння: ідентифікатор, підпис у звіті, втрати, матриця."""

    key: str
    title: str
    loss: Fraction
    matrix: StochasticDecision


def main() -> None:
    args = _parse_args()
    model = load_variant(args.data_dir, args.variant)
    dist = compute_distributions(model)
    rng = random.Random(args.seed)

    deterministic = bayes_deterministic(dist)
    stochastic = bayes_stochastic(dist)
    baseline = prior_guess(model)
    candidates = [
        Candidate(
            "bayes_deterministic",
            r"Детерміністична $\delta_D$",
            deterministic_loss(deterministic, dist),
            as_stochastic(deterministic, model.message_count),
        ),
        Candidate(
            "bayes_stochastic",
            r"Стохастична $\delta_S$",
            stochastic_loss(stochastic, dist),
            stochastic,
        ),
        Candidate(
            "prior_guess",
            "Апріорне вгадування",
            deterministic_loss(baseline, dist),
            as_stochastic(baseline, model.message_count),
        ),
    ]
    rates = [simulate_error_rate(model, c.matrix, args.trials, rng) for c in candidates]

    out = args.output
    _write_csv(out / "posterior.csv", _matrix_rows("C", dist.posterior))
    _write_csv(out / "deterministic.csv", [["C", "M"], *map(list, enumerate(deterministic))])
    _write_csv(out / "stochastic.csv", _matrix_rows("C", stochastic))
    _write_csv(
        out / "losses.csv",
        [["decision", "loss_exact", "loss", "error_rate"]]
        + [
            [c.key, str(c.loss), f"{float(c.loss):.6f}", f"{rate:.6f}"]
            for c, rate in zip(candidates, rates)
        ],
    )

    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    rendered = {
        "input_probabilities": latex.input_probabilities(model),
        "encryption_table": latex.encryption_table(model.table),
        "ciphertext_probabilities": latex.probability_vectors([("$P(C_i)$", dist.ciphertext)]),
        "posterior": latex.posterior_table(dist),
        "deterministic": latex.deterministic_table(deterministic, dist),
        "stochastic": latex.stochastic_table(stochastic),
        "losses": latex.losses_table(
            [(c.title, c.loss, rate) for c, rate in zip(candidates, rates)]
        ),
    }
    for name, body in rendered.items():
        (tables / f"{name}.tex").write_text(body, encoding="utf-8")

    for c, rate in zip(candidates, rates):
        print(f"{c.key:<20} l = {c.loss} = {float(c.loss):.4f}, частота помилок {rate:.4f}")
    print(f"Результати збережено в {out}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", type=int, default=5, help="номер варіанта (default: 5)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="каталог з CSV варіанта")
    parser.add_argument("--output", type=Path, default=Path("results"), help="каталог результатів")
    parser.add_argument("--trials", type=int, default=100_000, help="кількість змодельованих перехоплень")
    parser.add_argument("--seed", type=int, default=2026, help="seed генератора для моделювання")
    return parser.parse_args()


def _matrix_rows(
    row_label: str, matrix: Sequence[Sequence[Fraction] | None]
) -> list[list[str]]:
    width = len(next(row for row in matrix if row is not None))
    header = [f"{row_label}\\M", *map(str, range(width))]
    return [header] + [
        [str(i), *(map(str, row) if row is not None else [""] * width)]
        for i, row in enumerate(matrix)
    ]


def _write_csv(path: Path, rows: Iterable[Sequence[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)


if __name__ == "__main__":
    main()
