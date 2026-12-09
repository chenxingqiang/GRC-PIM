"""The E6 report must fail loudly on missing calibration fields (review P1).

The pre-submission review required that missing NLL/Brier fields in a block
raise instead of silently counting as zero ("runner 的 missing NLL/Brier 最好
fail-fast"). These tests pin that behaviour.
"""
import numpy as np
import pytest

from pim_predecoder.scripts.e6_report import bc, bern


def _block(methods):
    return {"blocks": [{"n_bits": 8, "n_symbols": 4, "methods": methods}]}


def test_missing_nll_sum_raises_keyerror():
    d = _block({"Bp": {"bit_errors": 1, "brier_sum": 0.5}})  # no nll_sum
    with pytest.raises(KeyError):
        bern(d, "Bp")


def test_present_fields_are_returned_not_defaulted():
    d = _block({"Bp": {"bit_errors": 3, "nll_sum": 1.25, "brier_sum": 0.5}})
    assert bern(d, "Bp") == pytest.approx(np.array([1.25]))
    assert bc(d, "Bp") == pytest.approx(np.array([3.0]))
