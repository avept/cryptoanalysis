from pathlib import Path

import pytest

from bayesian_decision.distributions import InducedDistributions, compute_distributions
from bayesian_decision.model import CipherModel, load_variant

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
VARIANT = 5


@pytest.fixture(scope="session")
def variant_model() -> CipherModel:
    return load_variant(DATA_DIR, VARIANT)


@pytest.fixture(scope="session")
def variant_dist(variant_model: CipherModel) -> InducedDistributions:
    return compute_distributions(variant_model)
