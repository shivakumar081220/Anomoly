import pytest

from calibrate_threshold import choose_threshold


def test_separable_scores_give_perfect_auc_and_midrange_threshold():
    threshold, auc, tpr, fpr = choose_threshold([0.01, 0.02, 0.03], [0.4, 0.6, 0.9])
    assert auc == 1.0 and tpr == 1.0 and fpr == 0.0
    assert 0.03 < threshold <= 0.4


def test_overlapping_scores_have_auc_between_half_and_one():
    _, auc, _, _ = choose_threshold([0.1, 0.2, 0.3, 0.4], [0.3, 0.5, 0.6, 0.7])
    assert 0.5 < auc < 1.0


def test_requires_both_classes():
    with pytest.raises(ValueError):
        choose_threshold([], [0.5])
