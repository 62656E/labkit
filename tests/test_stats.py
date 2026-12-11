from functools import partial

import numpy as np
import pytest
from scipy.stats import levene, shapiro

from labkit.stats import run_tests


@pytest.fixture
def sample():
    return np.random.default_rng(0).standard_normal(50)


def test_single_sample_tests_indexed_by_name(sample):
    results = run_tests({"Shapiro-Wilk": shapiro}, sample)
    expected = shapiro(sample)
    assert list(results.index) == ["Shapiro-Wilk"]
    assert results.index.name == "Test"
    assert list(results.columns) == ["Statistic", "p"]
    assert results.loc["Shapiro-Wilk", "Statistic"] == pytest.approx(expected.statistic)
    assert results.loc["Shapiro-Wilk", "p"] == pytest.approx(expected.pvalue)


def test_group_tests_receive_every_group_and_partials_apply():
    rng = np.random.default_rng(1)
    groups = [rng.normal(scale=scale, size=30) for scale in (1, 2, 3)]
    results = run_tests({"Brown-Forsythe": partial(levene, center="median")}, *groups)
    expected = levene(*groups, center="median")
    assert results.loc["Brown-Forsythe", "Statistic"] == pytest.approx(expected.statistic)


def test_test_not_returning_a_pair_raises(sample):
    with pytest.raises(TypeError, match="Test `Mean` must return"):
        run_tests({"Mean": np.mean}, sample)


def test_errors_inside_a_test_are_not_relabelled():
    with pytest.raises(ValueError, match="at least two samples"):
        run_tests({"Levene": levene}, np.zeros(5))
