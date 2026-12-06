"""Decorate a resolver with durable publication and authoritative source rereads."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pysatl_criterion.hypothesis_testing.limit_distribution.base import (
    AbstractLimitDistributionResolver,
)
from pysatl_criterion.persistence.models.distribution_key import DistributionKey
from pysatl_criterion.persistence.models.limit_distribution import LimitDistributionModel
from pysatl_criterion.statistics.goodness_of_fit.goodness_of_fit_statistic import (
    AbstractGoodnessOfFitStatistic,
)


if TYPE_CHECKING:
    from pysatl_criterion.hypothesis_testing.distribution_service import DistributionService


class PersistingLimitDistributionResolver(AbstractLimitDistributionResolver):
    """Save delegated values and return the source actually accepted by storage."""

    def __init__(
        self, resolver: AbstractLimitDistributionResolver, service: DistributionService
    ) -> None:
        self._resolver, self._service = resolver, service

    def resolve(
        self, statistic: AbstractGoodnessOfFitStatistic, sample_size: int
    ) -> list[float] | None:
        """Propagate absence and errors; never return a rejected local population."""
        key = DistributionKey.from_statistic(statistic, sample_size)
        values = self._resolver.resolve(statistic, sample_size)
        if values is None:
            return None
        self._service.validate_population(values, len(values))
        self._service.save_distribution(
            LimitDistributionModel.from_statistic(statistic, sample_size, values)
        )
        source = self._service.read_distribution(key)
        if source is None:
            raise LookupError("Distribution is missing after publication")
        return source.results_statistics
