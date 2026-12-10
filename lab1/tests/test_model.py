from fractions import Fraction
from pathlib import Path

import pytest

from bayesian_decision.model import CipherModel, load_variant

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
HALF = Fraction(1, 2)


def test_variant_5_matches_the_task_dimensions() -> None:
    model = load_variant(DATA_DIR, 5)

    assert model.message_count == model.key_count == model.ciphertext_count == 20
    assert model.message_probs[:5] == (Fraction("0.11"),) * 5
    assert model.message_probs[5:] == (Fraction("0.03"),) * 15
    assert set(model.key_probs) == {Fraction("0.05")}
    assert model.encrypt(key=0, message=0) == 5
    assert model.encrypt(key=19, message=19) == 0


def test_rejects_distribution_not_summing_to_one() -> None:
    with pytest.raises(ValueError, match="сума"):
        CipherModel((HALF, Fraction(1, 4)), (Fraction(1),), ((0, 1),))


def test_rejects_non_injective_encryption() -> None:
    with pytest.raises(ValueError, match="ін'єктивним"):
        CipherModel((HALF, HALF), (Fraction(1),), ((0, 0),))


def test_rejects_table_of_wrong_shape() -> None:
    with pytest.raises(ValueError, match="рядків"):
        CipherModel((HALF, HALF), (HALF, HALF), ((0, 1),))
