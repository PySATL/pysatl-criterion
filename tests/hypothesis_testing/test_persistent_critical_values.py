"""The test runner and experiments share persisted distribution calculations."""

from collections.abc import Callable, Iterator
from decimal import Decimal
from functools import partial
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
from sqlalchemy import func, select

from pysatl_criterion.distribution import NormalDistributionDescriptor
from pysatl_criterion.hypothesis_testing.distribution_service import (
    DistributionNotFoundError,
    DistributionService,
)
from pysatl_criterion.hypothesis_testing.goodness_of_fit_test.goodness_of_fit_test import (
    CriticalValueDecisionMethod,
    GoodnessOfFitTest,
)
from pysatl_criterion.hypothesis_testing.limit_distribution import (
    AbstractLimitDistributionResolver,
    CompositeLimitDistributionResolver,
    MonteCarloLimitDistributionResolver,
    PersistingLimitDistributionResolver,
    StorageLimitDistributionResolver,
)
from pysatl_criterion.persistence.models.critical_value import CriticalValueModel
from pysatl_criterion.persistence.models.distribution_calculation import DistributionCalculation
from pysatl_criterion.persistence.models.distribution_key import DistributionKey
from pysatl_criterion.persistence.models.limit_distribution import LimitDistributionModel
from pysatl_criterion.persistence.sqlalchemy.database import AlchemyDatabase
from pysatl_criterion.persistence.sqlalchemy.models.distribution_calculation import (
    DistributionVersionORM,
)
from pysatl_criterion.persistence.sqlalchemy.storage import DistributionStorage
from pysatl_criterion.persistence.sqlalchemy.types import CompressedFloatArray
from pysatl_criterion.persistence.sqlalchemy.unit_of_work import AlchemyUnitOfWork
from pysatl_criterion.persistence.unit_of_work import IUnitOfWork
from pysatl_criterion.statistics.alternative import AlternativeType
from pysatl_criterion.statistics.goodness_of_fit.continuous.normal import (
    ShapiroWilkNormalityGofStatistic,
)


@pytest.fixture
def database(tmp_path: Path) -> Iterator[AlchemyDatabase]:
    database = AlchemyDatabase(f"sqlite:///{tmp_path / 'calculation.sqlite'}")
    database.init()
    try:
        yield database
    finally:
        database.dispose()


@pytest.fixture
def uow_factory(database: AlchemyDatabase) -> Callable[[], IUnitOfWork]:
    def create() -> IUnitOfWork:
        return AlchemyUnitOfWork(database.session_factory)

    return create


@pytest.fixture
def statistic() -> ShapiroWilkNormalityGofStatistic:
    return ShapiroWilkNormalityGofStatistic(NormalDistributionDescriptor.DEFAULT.parse({}))


def prepared(values: list[float] | None) -> Mock:
    resolver = Mock(spec=AbstractLimitDistributionResolver)
    resolver.resolve.return_value = values
    return resolver


def test_multiple_levels_are_calculated_once_and_read_after_catalog_replacement(
    database: AlchemyDatabase,
    uow_factory: Callable[[], IUnitOfWork],
    statistic: ShapiroWilkNormalityGofStatistic,
) -> None:
    service = DistributionService(uow_factory)
    resolver = prepared([0.0, 0.0, 0.0, 10.0])
    result = service.resolve_critical_values(
        statistic, 8, [Decimal("0.5"), Decimal("0.9")], resolver=resolver
    )
    resolver.resolve.assert_called_once_with(statistic, 8)
    assert [value.lower_value for value in result.critical_values] == pytest.approx([0.0, 7.0])
    assert service.get_result(result.result_id) == result
    archived = service.get_result_distribution(result.result_id)
    assert archived is not None and archived.results_statistics == [0, 0, 0, 10]
    with patch.object(service, "_calculate", side_effect=AssertionError("Must use saved bounds")):
        reused = service.resolve_critical_values(statistic, 8, [Decimal("0.5"), Decimal("0.9")])
    assert reused == result
    newer = service.resolve_critical_values(
        statistic, 8, [Decimal("0.5")], resolver=prepared([20.0] * 5)
    )
    assert newer.source_id != result.source_id
    assert service.get_result(result.result_id) == result
    archived = service.get_result_distribution(result.result_id)
    assert archived is not None and archived.results_statistics == [0, 0, 0, 10]
    with database.session_factory() as session:
        assert session.scalar(select(func.count()).select_from(DistributionVersionORM)) == 2


def test_decision_method_uses_same_saved_bounds_without_running_monte_carlo(
    uow_factory: Callable[[], IUnitOfWork],
    statistic: ShapiroWilkNormalityGofStatistic,
) -> None:
    service = DistributionService(uow_factory)
    result = service.resolve_critical_values(
        statistic, 8, [Decimal("0.25")], resolver=prepared([0.8, 0.9, 0.95, 0.99])
    )
    with patch.object(service, "_calculate", side_effect=AssertionError("Must use cached bounds")):
        decision = GoodnessOfFitTest(statistic).test(
            [0, 1, 2, 3, 4, 5, 6, 20], 0.25, CriticalValueDecisionMethod(provider=service)
        )
    assert decision.critical_value == result.critical_values[0].lower_value
    assert isinstance(decision.critical_value, float)
    assert decision.rejected == (decision.statistic < decision.critical_value)


def test_rejected_population_never_becomes_the_source_of_reported_bounds(
    uow_factory: Callable[[], IUnitOfWork],
    statistic: ShapiroWilkNormalityGofStatistic,
) -> None:
    service = DistributionService(uow_factory)
    original = service.resolve_critical_values(
        statistic, 8, [Decimal("0.25")], resolver=prepared([0.0, 1.0, 2.0, 3.0])
    )
    rejected = service.resolve_critical_values(
        statistic, 8, [Decimal("0.25")], resolver=prepared([50.0, 60.0, 70.0, 80.0])
    )
    assert rejected == original


def test_storage_first_resolver_does_not_call_fallback(
    database: AlchemyDatabase,
    uow_factory: Callable[[], IUnitOfWork],
    statistic: ShapiroWilkNormalityGofStatistic,
) -> None:
    service = DistributionService(uow_factory)
    simulated = prepared([0.1, 0.2, 0.3, 0.4])
    resolver = CompositeLimitDistributionResolver(
        [
            StorageLimitDistributionResolver(DistributionStorage(database)),
            PersistingLimitDistributionResolver(simulated, service),
        ]
    )
    assert resolver.resolve(statistic, 8) == [0.1, 0.2, 0.3, 0.4]
    assert resolver.resolve(statistic, 8) == [0.1, 0.2, 0.3, 0.4]
    simulated.resolve.assert_called_once()


@pytest.mark.parametrize("values", [[], [float("nan")], [float("inf")], [True], [0.0] * 11])
def test_invalid_resolver_populations_are_rejected_before_saving(
    uow_factory: Callable[[], IUnitOfWork],
    statistic: ShapiroWilkNormalityGofStatistic,
    values: list[float],
) -> None:
    service = DistributionService(uow_factory, max_statistics=10)
    with pytest.raises(ValueError):
        service.resolve_critical_values(statistic, 8, [Decimal("0.05")], resolver=prepared(values))
    assert (
        service.read_distribution(LimitDistributionModel.from_statistic(statistic, 8, [0.0]).key)
        is None
    )


def test_oversized_source_is_rejected_before_decompression(
    uow_factory: Callable[[], IUnitOfWork],
    statistic: ShapiroWilkNormalityGofStatistic,
) -> None:
    service = DistributionService(uow_factory, max_statistics=10)
    service.save_distribution(LimitDistributionModel.from_statistic(statistic, 8, [0.0] * 11))
    with (
        patch.object(
            CompressedFloatArray,
            "process_result_value",
            side_effect=AssertionError("Must not decode"),
        ),
        pytest.raises(ValueError, match="outside"),
    ):
        service.resolve_critical_values(statistic, 8, [Decimal("0.05")])


@pytest.mark.parametrize("levels", [[], [Decimal(0)], [Decimal("0.05"), Decimal(".050")]])
def test_invalid_requests_do_not_start_simulation(
    uow_factory: Callable[[], IUnitOfWork],
    statistic: ShapiroWilkNormalityGofStatistic,
    levels: list[Decimal],
) -> None:
    resolver = prepared([0.0])
    with pytest.raises(ValueError):
        DistributionService(uow_factory).resolve_critical_values(
            statistic, 8, levels, resolver=resolver
        )
    resolver.resolve.assert_not_called()


def test_missing_source_and_resolver_absence_are_explicit_errors(
    uow_factory: Callable[[], IUnitOfWork],
    statistic: ShapiroWilkNormalityGofStatistic,
) -> None:
    service = DistributionService(uow_factory)
    with pytest.raises(DistributionNotFoundError):
        service.resolve_critical_values(statistic, 8, [Decimal("0.05")])
    with pytest.raises(DistributionNotFoundError):
        service.resolve_critical_values(statistic, 8, [Decimal("0.05")], resolver=prepared(None))
    assert service.get_result("missing") is None
    assert service.get_result_distribution("missing") is None


def test_seeded_monte_carlo_is_repeatable_without_changing_global_random_state(
    statistic: ShapiroWilkNormalityGofStatistic,
) -> None:
    state = np.random.get_state()
    assert isinstance(state, tuple)
    first = MonteCarloLimitDistributionResolver(8, seed=42).resolve(statistic, 8)
    assert first == MonteCarloLimitDistributionResolver(8, seed=42).resolve(statistic, 8)
    assert first != MonteCarloLimitDistributionResolver(8, seed=43).resolve(statistic, 8)
    actual_state = np.random.get_state()
    assert isinstance(actual_state, tuple)
    assert state[0] == actual_state[0]
    np.testing.assert_array_equal(state[1], actual_state[1])
    assert state[2:] == actual_state[2:]


def test_source_fingerprint_distinguishes_equal_count_populations(
    statistic: ShapiroWilkNormalityGofStatistic,
) -> None:
    a = LimitDistributionModel.from_statistic(statistic, 8, [0.0, 0.0, 1.0])
    b = LimitDistributionModel.from_statistic(statistic, 8, [0.0, 1.0, 1.0])
    assert DistributionCalculation.source_identity(a) != DistributionCalculation.source_identity(b)


def test_resolver_and_provider_cannot_be_supplied_together() -> None:
    with pytest.raises(ValueError, match="not both"):
        CriticalValueDecisionMethod(prepared([0.0]), provider=Mock())


def test_in_memory_decision_preserves_levels_beyond_database_precision(
    statistic: ShapiroWilkNormalityGofStatistic,
) -> None:
    method = CriticalValueDecisionMethod(prepared([0.0, 1.0, 2.0, 3.0]))
    result = method.decide(statistic, 0.0, 1e-12, 8)
    assert result.critical_value == pytest.approx(3e-12, rel=1e-12, abs=0)


def test_historical_bounds_read_does_not_decode_statistics(
    uow_factory: Callable[[], IUnitOfWork],
    statistic: ShapiroWilkNormalityGofStatistic,
) -> None:
    service = DistributionService(uow_factory)
    result = service.resolve_critical_values(
        statistic, 8, [Decimal("0.05")], resolver=prepared([0.0, 1.0, 2.0])
    )
    with patch.object(
        CompressedFloatArray, "process_result_value", side_effect=AssertionError("Must not decode")
    ):
        assert service.get_result(result.result_id) == result


def test_catalog_change_between_requested_levels_retries_with_one_source(
    uow_factory: Callable[[], IUnitOfWork],
    statistic: ShapiroWilkNormalityGofStatistic,
) -> None:
    service = DistributionService(uow_factory)
    service.save_distribution(LimitDistributionModel.from_statistic(statistic, 8, [0.0] * 4))
    original = service.get_critical_value
    calls = 0

    def get_and_change(
        key: DistributionKey,
        level: Decimal,
        alternative: AlternativeType,
        *,
        minimum_statistics: int | None = None,
        max_statistics: int | None = None,
    ) -> CriticalValueModel:
        nonlocal calls
        result = original(
            key,
            level,
            alternative,
            minimum_statistics=minimum_statistics,
            max_statistics=max_statistics,
        )
        calls += 1
        if calls == 1:
            service.save_distribution(
                LimitDistributionModel.from_statistic(statistic, 8, [10.0] * 5)
            )
        return result

    with patch.object(service, "get_critical_value", side_effect=get_and_change):
        result = service.resolve_critical_values(statistic, 8, [Decimal("0.05"), Decimal("0.1")])
    assert calls == 4
    assert [value.monte_carlo_count for value in result.critical_values] == [5, 5]
    assert [value.lower_value for value in result.critical_values] == [10.0, 10.0]


def test_results_survive_database_disposal(
    tmp_path: Path, statistic: ShapiroWilkNormalityGofStatistic
) -> None:
    url = f"sqlite:///{tmp_path / 'reopen.sqlite'}"
    database = AlchemyDatabase(url)
    try:
        database.init()
        service = DistributionService(partial(AlchemyUnitOfWork, database.session_factory))
        result = service.resolve_critical_values(
            statistic, 8, [Decimal("0.05")], resolver=prepared([0.0, 1.0, 2.0])
        )
    finally:
        database.dispose()
    reopened = AlchemyDatabase(url)
    try:
        reopened.init()
        service = DistributionService(partial(AlchemyUnitOfWork, reopened.session_factory))
        assert service.get_result(result.result_id) == result
    finally:
        reopened.dispose()
