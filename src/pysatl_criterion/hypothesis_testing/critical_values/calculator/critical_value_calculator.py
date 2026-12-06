import numpy as np
from typing_extensions import override

from pysatl_criterion.hypothesis_testing.critical_values.calculator.model import (
    CriticalValueCalculator,
)


class LeftCriticalValueCalculator(CriticalValueCalculator[float]):
    """
    Critical value calculator for left-tailed tests.
    """

    @override
    def calculate(
        self,
        limit_distribution: list[float],
        significance_level: float,
    ) -> float:
        """
        Calculate the lower-tail critical value.

        :param limit_distribution: simulated or theoretical limit distribution values.
        :param significance_level: test significance level.
        :return: critical value at the lower-tail significance quantile.
        """
        return float(np.quantile(limit_distribution, q=significance_level, method="linear"))


class RightCriticalValueCalculator(CriticalValueCalculator[float]):
    """
    Critical value calculator for right-tailed tests.
    """

    @override
    def calculate(
        self,
        limit_distribution: list[float],
        significance_level: float,
    ) -> float:
        """
        Calculate the upper-tail critical value.

        :param limit_distribution: simulated or theoretical limit distribution values.
        :param significance_level: test significance level.
        :return: critical value at the upper-tail significance quantile.
        """
        return float(np.quantile(limit_distribution, q=1 - significance_level, method="linear"))


class TwoSidedCriticalValueCalculator(CriticalValueCalculator[tuple[float, float]]):
    """
    Critical value calculator for two-sided tests.
    """

    @override
    def calculate(
        self,
        limit_distribution: list[float],
        significance_level: float,
    ) -> tuple[float, float]:
        """
        Calculate lower and upper critical values for a two-sided test.

        :param limit_distribution: simulated or theoretical limit distribution values.
        :param significance_level: test significance level split between both tails.
        :return: tuple of lower and upper critical values.
        """
        sl = significance_level / 2
        left = float(np.quantile(limit_distribution, q=sl, method="linear"))
        right = float(np.quantile(limit_distribution, q=1 - sl, method="linear"))

        return left, right
