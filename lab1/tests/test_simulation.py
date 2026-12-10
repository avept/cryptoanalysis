import math
import random
from fractions import Fraction

from bayesian_decision.decision import (
    as_stochastic,
    bayes_deterministic,
    bayes_stochastic,
    deterministic_loss,
    prior_guess,
    stochastic_loss,
)
from bayesian_decision.distributions import InducedDistributions
from bayesian_decision.model import CipherModel
from bayesian_decision.simulation import simulate_error_rate

TRIALS = 50_000
SIGMAS = 4


def test_prior_guess_ignores_the_ciphertext(
    variant_model: CipherModel, variant_dist: InducedDistributions
) -> None:
    decision = prior_guess(variant_model)

    assert set(decision) == {0}
    assert deterministic_loss(decision, variant_dist) == Fraction("0.89")


def test_empirical_error_rates_match_average_losses(
    variant_model: CipherModel, variant_dist: InducedDistributions
) -> None:
    rng = random.Random(2026)
    message_count = variant_model.message_count
    deterministic = as_stochastic(bayes_deterministic(variant_dist), message_count)
    stochastic = bayes_stochastic(variant_dist)

    for decision in (deterministic, stochastic):
        expected = float(stochastic_loss(decision, variant_dist))
        tolerance = SIGMAS * math.sqrt(expected * (1 - expected) / TRIALS)
        observed = simulate_error_rate(variant_model, decision, TRIALS, rng)
        assert abs(observed - expected) < tolerance
