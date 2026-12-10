from fractions import Fraction
from pathlib import Path

from bayesian_decision.distributions import compute_distributions
from bayesian_decision.model import CipherModel, load_variant

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
HALF = Fraction(1, 2)


def test_latin_square_cipher_with_uniform_keys_is_perfectly_secret() -> None:
    prior = (Fraction(1, 4), Fraction(3, 4))
    model = CipherModel(prior, (HALF, HALF), ((0, 1), (1, 0)))

    dist = compute_distributions(model)

    assert dist.ciphertext == (HALF, HALF)
    assert dist.joint == ((Fraction(1, 8), Fraction(3, 8)), (Fraction(1, 8), Fraction(3, 8)))
    assert dist.posterior == (prior, prior)


def test_posterior_is_undefined_for_impossible_ciphertext() -> None:
    model = CipherModel((HALF, HALF), (Fraction(1),), ((0, 2),))

    dist = compute_distributions(model)

    assert dist.ciphertext == (HALF, Fraction(0), HALF)
    assert dist.posterior[1] is None
    assert dist.posterior[0] == (Fraction(1), Fraction(0))


def test_variant_5_distributions_are_consistent() -> None:
    model = load_variant(DATA_DIR, 5)

    dist = compute_distributions(model)

    assert sum(dist.ciphertext) == 1
    message_marginal = tuple(sum(column) for column in zip(*dist.joint))
    assert message_marginal == model.message_probs
    assert all(row is not None and sum(row) == 1 for row in dist.posterior)
    assert dist.ciphertext[0] == Fraction("0.054")
    assert dist.ciphertext[19] == Fraction("0.078")
