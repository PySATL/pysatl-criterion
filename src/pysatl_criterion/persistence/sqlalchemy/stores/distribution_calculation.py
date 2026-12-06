"""Versioned sources and results using short caller-owned transactions."""

import json
from dataclasses import asdict
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from pysatl_criterion.persistence.models.critical_value import CriticalValueModel
from pysatl_criterion.persistence.models.distribution_calculation import DistributionCalculation
from pysatl_criterion.persistence.models.distribution_key import DistributionKey
from pysatl_criterion.persistence.models.limit_distribution import LimitDistributionModel
from pysatl_criterion.persistence.sqlalchemy.models.distribution_calculation import (
    DistributionCalculationORM,
    DistributionVersionORM,
)
from pysatl_criterion.persistence.sqlalchemy.stores.base import AlchemyStorage
from pysatl_criterion.persistence.stores.distribution_calculation import (
    IDistributionCalculationStorage,
)
from pysatl_criterion.statistics.alternative import AlternativeType


class AlchemyDistributionCalculationStorage(AlchemyStorage, IDistributionCalculationStorage):
    """Never overwrite historical sources or their calculated bounds."""

    def insert(self, result: DistributionCalculation, source: LimitDistributionModel) -> None:
        """Store source and bounds atomically, allowing identical concurrent retries."""
        if DistributionCalculation.create(source, result.critical_values) != result:
            raise ValueError("Calculation identity does not match its source and bounds")
        source_id = result.source_id
        if self._session.get(DistributionVersionORM, source_id) is None:
            try:
                with self._session.begin_nested():
                    self._session.add(
                        DistributionVersionORM(
                            source_id=source_id,
                            identity_json=json.dumps(asdict(source.key)),
                            monte_carlo_count=source.monte_carlo_count,
                            results_statistics=source.results_statistics,
                        )
                    )
                    self._session.flush()
            except IntegrityError:
                if self._session.get(DistributionVersionORM, source_id) is None:
                    raise
        if self._session.get(DistributionCalculationORM, result.result_id) is None:
            try:
                with self._session.begin_nested():
                    self._session.add(
                        DistributionCalculationORM(
                            result_id=result.result_id,
                            source_id=source_id,
                            method=result.method,
                            bounds_json=json.dumps(
                                [
                                    {
                                        "alpha": str(value.significance_level),
                                        "alternative": value.alternative_type.value,
                                        "count": value.monte_carlo_count,
                                        "lower": value.lower_value,
                                        "upper": value.upper_value,
                                    }
                                    for value in result.critical_values
                                ]
                            ),
                        )
                    )
                    self._session.flush()
            except IntegrityError:
                if self._session.get(DistributionCalculationORM, result.result_id) is None:
                    raise

    def get(self, result_id: str) -> DistributionCalculation | None:
        """Read bounds and identity metadata without loading the statistics blob."""
        row = self._session.get(DistributionCalculationORM, result_id)
        if row is None:
            return None
        identity = self._session.execute(
            select(DistributionVersionORM.identity_json).where(
                DistributionVersionORM.source_id == row.source_id
            )
        ).scalar_one()
        key = DistributionKey(**json.loads(identity))
        values = tuple(
            CriticalValueModel(
                key,
                value["count"],
                Decimal(value["alpha"]),
                AlternativeType(value["alternative"]),
                value["lower"],
                value["upper"],
            )
            for value in json.loads(row.bounds_json)
        )
        return DistributionCalculation(row.result_id, row.source_id, values, row.method)

    def get_distribution(self, result_id: str) -> LimitDistributionModel | None:
        """Load the source version referenced by an immutable result."""
        row = self._session.get(DistributionCalculationORM, result_id)
        if row is None:
            return None
        source = self._session.get(DistributionVersionORM, row.source_id)
        if source is None:
            raise LookupError("Archived distribution is missing")
        key = DistributionKey(**json.loads(source.identity_json))
        return LimitDistributionModel(
            key.criterion_code,
            key.criterion_parameters,
            key.sample_size,
            source.monte_carlo_count,
            source.results_statistics,
            key.criterion_configuration,
        )
