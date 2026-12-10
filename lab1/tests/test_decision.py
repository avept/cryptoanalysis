import random
from fractions import Fraction

from bayesian_decision.decision import bayes_deterministic, deterministic_loss
from bayesian_decision.distributions import InducedDistributions, compute_distributions
from bayesian_decision.model import CipherModel

VARIANT_5_BAYES_LOSS = Fraction(1483, 2000)
SAMPLES = 2000


def closed_form_bayes_loss(dist: InducedDistributions) -> Fraction:
    """Σ_C (P(C) − max_M P(M, C)): мінімум середніх втрат за твердженням 1."""
    return sum((p_c - max(row) for row, p_c in zip(dist.joint, dist.ciphertext)), Fraction(0))


def test_deterministic_decision_on_a_small_cipher() -> None:
    model = CipherModel(
        (Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)),
        (Fraction(3, 4), Fraction(1, 4)),
        ((0, 1, 2), (1, 2, 0)),
    )
    dist = compute_distributions(model)

    decision = bayes_deterministic(dist)

    assert dist.joint == (
        (Fraction(3, 8), Fraction(0), Fraction(1, 24)),
        (Fraction(1, 8), Fraction(1, 4), Fraction(0)),
        (Fraction(0), Fraction(1, 12), Fraction(1, 8)),
    )
    assert decision == (0, 1, 2)
    assert deterministic_loss(decision, dist) == Fraction(1, 4)
    assert deterministic_loss(decision, dist) == closed_form_bayes_loss(dist)


def test_ties_are_broken_towards_the_smallest_message_index() -> None:
    half = Fraction(1, 2)
    dist = compute_distributions(CipherModel((half, half), (half, half), ((0, 1), (1, 0))))

    assert bayes_deterministic(dist) == (0, 0)


def test_variant_5_deterministic_decision_picks_a_posterior_maximum(
    variant_dist: InducedDistributions,
) -> None:
    decision = bayes_deterministic(variant_dist)

    for c, posterior in enumerate(variant_dist.posterior):
        assert posterior is not None
        assert posterior[decision[c]] == max(posterior)
    assert deterministic_loss(decision, variant_dist) == VARIANT_5_BAYES_LOSS
    assert closed_form_bayes_loss(variant_dist) == VARIANT_5_BAYES_LOSS


def test_no_sampled_deterministic_decision_beats_the_bayes_one(
    variant_dist: InducedDistributions,
) -> None:
    rng = random.Random(2026)
    best = deterministic_loss(bayes_deterministic(variant_dist), variant_dist)
    messages = range(len(variant_dist.joint[0]))

    for _ in range(SAMPLES):
        decision = tuple(rng.choice(messages) for _ in variant_dist.joint)
        assert deterministic_loss(decision, variant_dist) >= best
