import numpy as np
import pytest

from src.paper_tables import closed_form_2x2


def test_closed_form_matches_textbook():
    # Matching pennies: everyone mixes 50/50, value 0.
    assert closed_form_2x2(np.array([[1.0, -1.0], [-1.0, 1.0]])) == pytest.approx((0.5, 0.5, 0.0))
    # Saddle point at (row 0, col 1): no mixed formula.
    assert closed_form_2x2(np.array([[3.0, 2.0], [1.0, 0.0]])) is None
