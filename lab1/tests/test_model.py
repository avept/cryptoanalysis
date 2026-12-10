from fractions import Fraction

import pytest

from bayesian_decision.model import CipherModel

HALF = Fraction(1, 2)


def test_variant_5_matches_the_task_dimensions(variant_model: CipherModel) -> None:
    m = variant_model
    assert m.message_count == m.key_count == m.ciphertext_count == 20
    assert m.message_probs[:5] == (Fraction("0.11"),) * 5
    assert m.message_probs[5:] == (Fraction("0.03"),) * 15
    assert set(m.key_probs) == {Fraction("0.05")}
    assert m.encrypt(key=0, message=0) == 5
    assert m.encrypt(key=19, message=19) == 0


def test_rejects_distribution_not_summing_to_one() -> None:
    with pytest.raises(ValueError, match="сума"):
        CipherModel((HALF, Fraction(1, 4)), (Fraction(1),), ((0, 1),))


def test_rejects_non_injective_encryption() -> None:
    with pytest.raises(ValueError, match="ін'єктивним"):
        CipherModel((HALF, HALF), (Fraction(1),), ((0, 0),))


def test_rejects_table_of_wrong_shape() -> None:
    with pytest.raises(ValueError, match="рядків"):
        CipherModel((HALF, HALF), (HALF, HALF), ((0, 1),))
