from fractions import Fraction

from bayesian_decision import latex
from bayesian_decision.decision import bayes_stochastic
from bayesian_decision.distributions import InducedDistributions


def test_posterior_table_marks_every_row_maximum(variant_dist: InducedDistributions) -> None:
    table = latex.posterior_table(variant_dist)

    body = table.split(r"\midrule")[1].split(r"\bottomrule")[0].strip().splitlines()
    assert len(body) == 20
    ties = sum(row.count(max(row)) for row in variant_dist.posterior if row is not None)
    assert table.count(r"\textbf") == ties == 28


def test_stochastic_table_prints_exact_fractions(variant_dist: InducedDistributions) -> None:
    table = latex.stochastic_table(bayes_stochastic(variant_dist))

    assert table.count("$1/3$") == 9
    assert table.count("$1/2$") == 4


def test_probability_vectors_keep_short_decimals_exact() -> None:
    table = latex.probability_vectors([("$P$", [Fraction("0.11"), Fraction(1, 3)])])

    assert "0.11 & 0.3333" in table
