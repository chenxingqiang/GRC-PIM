"""A seed is not the sampling unit for the pooled conditional probability."""
import numpy as np

from pim_predecoder.scripts.percodeword_analysis import pooled_risk, risk_counts


def test_pooled_leakage_counts_harmful_words_before_dividing():
    use = np.full(10, True)
    harm = np.arange(10) != 0
    first = risk_counts(use, ~harm, harm)
    second = risk_counts(~use, harm, ~harm)
    r = pooled_risk([first, second])
    assert (r["accepted_harmful"], r["harmful"]) == (9, 10)
    assert r["coverage"] == 0.5 and r["harmful_leakage"] == 0.9
    assert r["rejected_beneficial"] == 9 and r["false_rejection"] == 0.9


def test_empty_condition_is_not_zero_risk():
    empty = np.empty(0, dtype=bool)
    r = pooled_risk([risk_counts(empty, empty, empty)])
    assert r["coverage"] is r["harmful_leakage"] is r["false_rejection"] is None
