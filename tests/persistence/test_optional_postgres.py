"""Keep computation and SQLite usable when the optional PostgreSQL driver is absent."""

import subprocess
import sys
from textwrap import dedent

import pytest


_BLOCK_POSTGRES = dedent("""
    import sys
    from collections.abc import Sequence
    from importlib.abc import MetaPathFinder
    from importlib.machinery import ModuleSpec
    from types import ModuleType

    class MissingPostgresDriver(MetaPathFinder):
        def find_spec(
            self,
            fullname: str,
            path: Sequence[str] | None = None,
            target: ModuleType | None = None,
        ) -> ModuleSpec | None:
            if fullname == 'psycopg2' or fullname.startswith('psycopg2.'):
                raise ModuleNotFoundError(
                    'PostgreSQL driver intentionally unavailable', name=fullname,
                )
            return None

    sys.meta_path.insert(0, MissingPostgresDriver())
""")


def _without_postgres(code: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", _BLOCK_POSTGRES + dedent(code)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_public_api_discovery_and_statistics_do_not_require_postgres() -> None:
    _without_postgres("""
        import math
        import sys
        from pysatl_criterion import DistributionType
        from pysatl_criterion.distribution import NormalDistributionDescriptor
        from pysatl_criterion.loader.distribution_loader import DistributionLoader
        from pysatl_criterion.statistics.goodness_of_fit.continuous.normal import (
            KolmogorovSmirnovNormalityGofStatistic,
        )
        from pysatl_criterion.utils.generator import get_available_generator
        from pysatl_criterion.utils.statistic import get_available_criteria

        assert get_available_criteria(DistributionType.NORMAL)
        generator = get_available_generator(DistributionType.NORMAL, {'mean': 0, 'var': 1})
        sample = generator.generate(8, random_state=42)
        statistic = KolmogorovSmirnovNormalityGofStatistic(
            NormalDistributionDescriptor.DEFAULT.parse({'mean': 0, 'var': 1})
        )
        assert math.isfinite(statistic.execute_statistic(sample))
        assert 'psycopg2' not in sys.modules
    """)


def test_sqlite_distribution_and_critical_value_round_trip_without_postgres() -> None:
    _without_postgres("""
        import sys
        from decimal import Decimal
        from pysatl_criterion.persistence.models.critical_value import CriticalValueModel
        from pysatl_criterion.persistence.models.limit_distribution import LimitDistributionModel
        from pysatl_criterion.persistence.queries.critical_value import CriticalValueLookupQuery
        from pysatl_criterion.persistence.sqlalchemy.database import AlchemyDatabase
        from pysatl_criterion.persistence.sqlalchemy.storage import (
            CriticalValueStorage, DistributionStorage,
        )
        from pysatl_criterion.statistics.alternative import AlternativeType

        database = AlchemyDatabase('sqlite:///:memory:')
        try:
            database.init()
            distributions = DistributionStorage(database)
            criticals = CriticalValueStorage(database)
            distribution = LimitDistributionModel('example', {}, 8, 4, [0.1, 0.2, 0.3, 0.4])
            assert distributions.insert(distribution)
            assert distributions.get(distribution.key) == distribution
            critical = CriticalValueModel(
                distribution.key, 4, Decimal('0.05'), AlternativeType.RIGHT, upper_value=0.4,
            )
            assert criticals.insert(critical)
            query = CriticalValueLookupQuery(
                distribution.key, 4, Decimal('0.05'), AlternativeType.RIGHT,
            )
            assert criticals.get(query) == critical
            assert 'psycopg2' not in sys.modules
        finally:
            database.dispose()
    """)


@pytest.mark.parametrize("scheme", ["postgresql", "postgresql+psycopg2"])
def test_missing_driver_fails_only_when_postgres_is_selected(scheme: str) -> None:
    _without_postgres(f"""
        from pysatl_criterion.persistence.sqlalchemy.database import AlchemyDatabase

        try:
            AlchemyDatabase('{scheme}://localhost/unused')
        except ModuleNotFoundError as error:
            assert error.name == 'psycopg2'
        else:
            raise AssertionError('PostgreSQL requires its optional driver')
    """)
