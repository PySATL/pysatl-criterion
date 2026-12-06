from collections.abc import Callable, Sequence
from decimal import Decimal
from math import isfinite

from pysatl_criterion.hypothesis_testing.critical_values.calculator import (
    critical_value_calculator as calculators,
)
from pysatl_criterion.hypothesis_testing.critical_values.provider import (
    AbstractCriticalValueProvider,
    CriticalBounds,
)
from pysatl_criterion.hypothesis_testing.limit_distribution.base import (
    AbstractLimitDistributionResolver,
)
from pysatl_criterion.persistence.models.critical_value import (
    CriticalValueModel,
    normalize_significance_level,
)
from pysatl_criterion.persistence.models.distribution_calculation import DistributionCalculation
from pysatl_criterion.persistence.models.distribution_key import DistributionKey
from pysatl_criterion.persistence.models.limit_distribution import LimitDistributionModel
from pysatl_criterion.persistence.queries.critical_value import CriticalValueLookupQuery
from pysatl_criterion.persistence.unit_of_work import IUnitOfWork
from pysatl_criterion.statistics.alternative import AlternativeType
from pysatl_criterion.statistics.goodness_of_fit.goodness_of_fit_statistic import (
    AbstractGoodnessOfFitStatistic,
)


class DistributionNotFoundError(LookupError):
    """No distribution exists for the requested identity."""


class DistributionChangedError(RuntimeError):
    """The source kept changing while critical values were being calculated."""


class DistributionService(AbstractCriticalValueProvider):
    """Share persistent distribution and critical-value acquisition across consumers."""

    def __init__(
        self,
        uow_factory: Callable[[], IUnitOfWork],
        max_attempts: int = 3,
        *,
        resolver: AbstractLimitDistributionResolver | None = None,
        minimum_statistics: int = 1,
        max_statistics: int = 100_000,
    ) -> None:
        for name, value in (
            ("max_attempts", max_attempts),
            ("minimum_statistics", minimum_statistics),
            ("max_statistics", max_statistics),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 < minimum_statistics <= max_statistics:
            raise ValueError("Statistic limits must be positive and ordered")
        self._resolver = resolver
        self._minimum_statistics = minimum_statistics
        self._max_statistics = max_statistics
        self._uow_factory = uow_factory
        self._max_attempts = max_attempts

    def read_distribution(self, key: DistributionKey) -> LimitDistributionModel | None:
        """Check stored count before decoding the source population when supported."""
        with self._uow_factory() as uow:
            source = uow.limit_distributions.get_bounded(
                key, minimum=self._minimum_statistics, maximum=self._max_statistics
            )
        if source is not None:
            self.validate_population(source.results_statistics, source.monte_carlo_count)
        return source

    def validate_population(self, values: list[float], count: int) -> None:
        """Validate resolver populations before any write to the catalog."""
        if not self._minimum_statistics <= count <= self._max_statistics:
            raise ValueError("Distribution count is outside configured statistic limits")
        if count != len(values) or any(
            isinstance(value, bool) or not isfinite(value) for value in values
        ):
            raise ValueError("Distribution contains missing or nonfinite statistics")

    def resolve_critical_values(
        self,
        statistic: AbstractGoodnessOfFitStatistic,
        sample_size: int,
        significance_levels: Sequence[Decimal],
        *,
        resolver: AbstractLimitDistributionResolver | None = None,
    ) -> DistributionCalculation:
        """Resolve, persist, and calculate several levels without an observed sample.

        Resolver composition selects the reuse policy. A supplied resolver is
        always called; it may read storage first or deliberately model a new
        source. If publication loses to another source, calculate from storage.
        The returned immutable result can be read after later catalog updates.
        """
        if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size <= 0:
            raise ValueError("sample_size must be a positive integer")
        levels = tuple(normalize_significance_level(level) for level in significance_levels)
        if not levels or len(set(levels)) != len(levels):
            raise ValueError("Significance levels must be nonempty and unique")
        key = DistributionKey.from_statistic(statistic, sample_size)
        alternative = statistic.alternative().type()
        if not isinstance(alternative, AlternativeType):
            raise TypeError("Statistic alternative must be an AlternativeType")
        selected = resolver if resolver is not None else self._resolver
        if selected is not None:
            from pysatl_criterion.hypothesis_testing.limit_distribution.persisting import (
                PersistingLimitDistributionResolver,
            )

            values = PersistingLimitDistributionResolver(selected, self).resolve(
                statistic, sample_size
            )
            if values is None:
                raise DistributionNotFoundError(f"Resolver returned no distribution for {key}")
        for _ in range(self._max_attempts):
            source = self.read_distribution(key)
            if source is None:
                raise DistributionNotFoundError(f"Distribution not found: {key}")
            bounds = tuple(
                self.get_critical_value(
                    key,
                    level,
                    alternative,
                    minimum_statistics=self._minimum_statistics,
                    max_statistics=self._max_statistics,
                )
                for level in levels
            )
            current = self.read_distribution(key)
            if (
                current is None
                or DistributionCalculation.source_identity(source)
                != (DistributionCalculation.source_identity(current))
                or any(bound.monte_carlo_count != source.monte_carlo_count for bound in bounds)
            ):
                continue
            result = DistributionCalculation.create(source, bounds)
            with self._uow_factory() as uow:
                uow.distribution_calculations.insert(result, source)
                uow.commit()
            return result
        raise DistributionChangedError(f"Distribution kept changing while resolving levels: {key}")

    def critical_value(
        self,
        statistic: AbstractGoodnessOfFitStatistic,
        sample_size: int,
        significance_level: Decimal,
    ) -> CriticalBounds:
        """Supply the same persisted bounds to CriticalValueDecisionMethod."""
        result = self.resolve_critical_values(statistic, sample_size, (significance_level,))
        value = result.critical_values[0]
        if value.lower_value is None:
            if value.upper_value is None:
                raise ValueError("Stored critical value has no bounds")
            return value.upper_value
        if value.upper_value is None:
            return value.lower_value
        return value.lower_value, value.upper_value

    def get_result(self, result_id: str) -> DistributionCalculation | None:
        """Read historical bounds without resolving or calculating anything."""
        with self._uow_factory() as uow:
            return uow.distribution_calculations.get(result_id)

    def get_result_distribution(self, result_id: str) -> LimitDistributionModel | None:
        """Read the historical population used by an immutable calculation."""
        with self._uow_factory() as uow:
            return uow.distribution_calculations.get_distribution(result_id)

    def save_distribution(self, data: LimitDistributionModel) -> bool:
        """Save an improvement and invalidate all derived values atomically."""
        with self._uow_factory() as uow:
            changed = uow.limit_distributions.insert(data)
            if changed:
                uow.critical_values.delete_for_distribution(data.key)
            uow.commit()
            return changed

    def save_distributions(
        self, models: Sequence[LimitDistributionModel]
    ) -> list[LimitDistributionModel]:
        """Save a batch and invalidate only changed identities in one transaction."""
        with self._uow_factory() as uow:
            saved = uow.limit_distributions.bulk_insert(models)
            for model in saved:
                uow.critical_values.delete_for_distribution(model.key)
            uow.commit()
            return saved

    def get_critical_value(
        self,
        key: DistributionKey,
        significance_level: Decimal,
        alternative_type: AlternativeType,
        *,
        minimum_statistics: int | None = None,
        max_statistics: int | None = None,
    ) -> CriticalValueModel:
        """Read or compute bounds, retrying if their source changed during calculation."""
        level = normalize_significance_level(significance_level)
        if not isinstance(alternative_type, AlternativeType):
            raise TypeError("alternative_type must be an AlternativeType")
        for _ in range(self._max_attempts):
            with self._uow_factory() as uow:
                if minimum_statistics is None and max_statistics is None:
                    distribution = uow.limit_distributions.get(key)
                else:
                    distribution = uow.limit_distributions.get_bounded(
                        key,
                        minimum=minimum_statistics if minimum_statistics is not None else 1,
                        maximum=max_statistics
                        if max_statistics is not None
                        else self._max_statistics,
                    )
                if distribution is None:
                    raise DistributionNotFoundError(f"Distribution not found: {key}")
                query = CriticalValueLookupQuery(
                    key, distribution.monte_carlo_count, level, alternative_type
                )
                cached = uow.critical_values.get(query)
                if cached is not None:
                    return cached

            # No session or database lock is held during the calculation.
            calculated = self._calculate(distribution, level, alternative_type)

            with self._uow_factory() as uow:
                if uow.critical_values.save_if_current(calculated):
                    # A concurrent calculator may have populated the same cache entry.
                    saved = uow.critical_values.get(query)
                    if saved is not None:
                        uow.commit()
                        return saved
        raise DistributionChangedError(
            f"Distribution changed during {self._max_attempts} calculation attempts: {key}"
        )

    @staticmethod
    def _calculate(
        distribution: LimitDistributionModel,
        significance_level: Decimal,
        alternative_type: AlternativeType,
    ) -> CriticalValueModel:
        lower: float | None = None
        upper: float | None = None
        level = float(significance_level)
        if alternative_type == AlternativeType.LEFT:
            lower = calculators.LeftCriticalValueCalculator().calculate(
                distribution.results_statistics, level
            )
        elif alternative_type == AlternativeType.RIGHT:
            upper = calculators.RightCriticalValueCalculator().calculate(
                distribution.results_statistics, level
            )
        else:
            lower, upper = calculators.TwoSidedCriticalValueCalculator().calculate(
                distribution.results_statistics, level
            )
        return CriticalValueModel(
            distribution.key,
            distribution.monte_carlo_count,
            significance_level,
            alternative_type,
            lower,
            upper,
        )
