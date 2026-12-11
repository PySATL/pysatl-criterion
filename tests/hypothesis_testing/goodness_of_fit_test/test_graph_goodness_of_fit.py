import pytest

from pysatl_criterion.statistics.goodness_of_fit.continuous.graph_goodness_of_fit import (
    AbstractGraphTestStatistic,
)


def test_abstract_graph_criterion():
    with pytest.raises(NotImplementedError) as exc_info:
        AbstractGraphTestStatistic.get_graph_stat([])
    assert str(exc_info.value) == "Method is not implemented"


def test_compute_dist():
    assert AbstractGraphTestStatistic._compute_dist([1.0, 3.0, 11.0]) == pytest.approx(1.0)
    assert AbstractGraphTestStatistic._compute_dist([5.0, 5.0, 5.0]) == 0.0
