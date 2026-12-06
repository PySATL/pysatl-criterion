import logging
from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
from typing_extensions import override

from pysatl_criterion.generator.model import AbstractRVSGenerator
from pysatl_criterion.persistence.models.distribution_key import DistributionKey
from pysatl_criterion.persistence.models.limit_distribution import LimitDistributionModel
from pysatl_criterion.persistence.stores.base import IStoreReader
from pysatl_criterion.statistics.goodness_of_fit.goodness_of_fit_statistic import (
    AbstractGoodnessOfFitStatistic,
)
from pysatl_criterion.utils.generator import get_hypothesis_generator


logger = logging.getLogger(__name__)


class AbstractLimitDistributionResolver(ABC):
    """
    Abstract resolver for goodness-of-fit statistic limit distributions.
    """

    @abstractmethod
    def resolve(
        self,
        statistic: AbstractGoodnessOfFitStatistic,
        sample_size: int,
    ) -> list[float] | None:
        """
        Resolve limit distribution values for a statistic and sample size.

        :param statistic: goodness-of-fit statistic definition.
        :param sample_size: sample size used for the limit distribution.
        :return: resolved limit distribution statistic values.
        """
        raise NotImplementedError("Method not implemented")


class MonteCarloLimitDistributionResolver(AbstractLimitDistributionResolver):
    """
    Resolver that estimates limit distributions with Monte Carlo simulation.
    """

    def __init__(
        self,
        monte_carlo_count: int,
        *,
        seed: int | None = None,
        generator_factory: Callable[[AbstractGoodnessOfFitStatistic], AbstractRVSGenerator]
        | None = None,
    ) -> None:
        """
        Initialize the Monte Carlo resolver.

        :param monte_carlo_count: number of simulated samples to generate.
        :param seed: optional nonnegative seed for a local NumPy random generator.
        :param generator_factory: optional factory for the statistic's null sample generator.
        :raises ValueError: if the count or seed is invalid.
        """
        if (
            isinstance(monte_carlo_count, bool)
            or not isinstance(monte_carlo_count, int)
            or monte_carlo_count <= 0
        ):
            raise ValueError("monte_carlo_count must be positive")

        if isinstance(seed, bool) or (seed is not None and (not isinstance(seed, int) or seed < 0)):
            raise ValueError("seed must be a nonnegative integer or None")
        self.monte_carlo_count = monte_carlo_count
        self.seed = seed
        self._generator_factory = generator_factory

    def resolve(
        self,
        statistic: AbstractGoodnessOfFitStatistic,
        sample_size: int,
    ) -> list[float]:
        """
        Estimate a limit distribution for the statistic by simulation.

        :param statistic: goodness-of-fit statistic definition.
        :param sample_size: simulated sample size.
        :return: simulated statistic values.
        :raises ValueError: if sample_size is not positive.
        """
        if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size <= 0:
            raise ValueError("sample_size must be positive")

        statistics = np.empty(self.monte_carlo_count)

        factory = (
            self._generator_factory
            if self._generator_factory is not None
            else get_hypothesis_generator
        )
        rvs_generator = factory(statistic)
        rng = np.random.default_rng(self.seed) if self.seed is not None else None

        for i in range(self.monte_carlo_count):
            sample = (
                rvs_generator.generate(sample_size)
                if rng is None
                else rvs_generator.generate(sample_size, random_state=rng)
            )
            statistics[i] = statistic.execute_statistic(sample)

        return list(statistics)


class StorageLimitDistributionResolver(AbstractLimitDistributionResolver):
    """
    Resolver that loads limit distributions from persistent storage.
    """

    def __init__(
        self, limit_distribution_storage: IStoreReader[LimitDistributionModel, DistributionKey]
    ):
        """
        Initialize the storage-backed resolver.

        :param limit_distribution_storage: limit distribution storage.
        """
        self.limit_distribution_storage = limit_distribution_storage

    @override
    def resolve(
        self,
        statistic: AbstractGoodnessOfFitStatistic,
        sample_size: int,
    ) -> list[float] | None:
        """
        Resolve limit distribution values from storage.

        :param statistic: goodness-of-fit statistic definition.
        :param sample_size: sample size used for the stored distribution.
        :return: stored statistic values, or None if no distribution is found.
        """
        limit_distribution = self.limit_distribution_storage.get(
            DistributionKey.from_statistic(statistic, sample_size)
        )

        return (
            list(limit_distribution.results_statistics) if limit_distribution is not None else None
        )


class CompositeLimitDistributionResolver(AbstractLimitDistributionResolver):
    """Try resolvers in order and return the first result that is not None."""

    def __init__(
        self,
        resolvers: list[AbstractLimitDistributionResolver],
    ) -> None:
        self._resolvers = list(resolvers)

    @override
    def resolve(
        self,
        statistic: AbstractGoodnessOfFitStatistic,
        sample_size: int,
    ) -> list[float] | None:
        """Return None if no resolver has a result, including an empty resolver list.

        Empty results are returned as-is. Exceptions from resolvers propagate.
        """
        for resolver in self._resolvers:
            results = resolver.resolve(statistic, sample_size)
            if results is not None:
                return results
        return None
