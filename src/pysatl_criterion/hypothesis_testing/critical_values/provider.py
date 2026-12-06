"""Shared critical-value acquisition used by tests and distribution experiments."""

from abc import ABC, abstractmethod
from decimal import Decimal
from typing import TypeAlias

from pysatl_criterion.hypothesis_testing.alternative_factory.alternative_factories import (
    AbstractAlternativeFactory,
)
from pysatl_criterion.hypothesis_testing.limit_distribution.base import (
    AbstractLimitDistributionResolver,
)
from pysatl_criterion.statistics.goodness_of_fit.goodness_of_fit_statistic import (
    AbstractGoodnessOfFitStatistic,
)


CriticalBounds: TypeAlias = float | tuple[float, float]


class AbstractCriticalValueProvider(ABC):
    """Obtain bounds without evaluating an observed sample."""

    @abstractmethod
    def critical_value(
        self,
        statistic: AbstractGoodnessOfFitStatistic,
        sample_size: int,
        significance_level: Decimal,
    ) -> CriticalBounds:
        """Return bounds appropriate to the statistic's declared alternative."""


class ResolverCriticalValueProvider(AbstractCriticalValueProvider):
    """Preserve in-memory testing through existing resolvers and calculators."""

    def __init__(self, resolver: AbstractLimitDistributionResolver) -> None:
        self.resolver = resolver

    def critical_value(
        self,
        statistic: AbstractGoodnessOfFitStatistic,
        sample_size: int,
        significance_level: Decimal,
    ) -> CriticalBounds:
        """Resolve a population and delegate its quantiles to the existing calculator."""
        # In-memory calculations are not restricted by database Decimal precision.
        level = float(significance_level)
        if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size <= 0:
            raise ValueError("sample_size must be positive")
        values = self.resolver.resolve(statistic, sample_size)
        if values is None:
            raise ValueError("Limit distribution cannot be None.")
        factory = AbstractAlternativeFactory.get_concrete_factory(statistic.alternative().type())
        return factory.get_critical_value_calculator().calculate(values, level)
