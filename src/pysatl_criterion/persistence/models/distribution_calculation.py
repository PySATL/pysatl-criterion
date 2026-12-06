"""Stable references to a saved source and its computed critical bounds."""

import hashlib
import json
import struct
from dataclasses import asdict, dataclass

from pysatl_criterion.persistence.models.critical_value import CriticalValueModel
from pysatl_criterion.persistence.models.limit_distribution import LimitDistributionModel


@dataclass(frozen=True)
class DistributionCalculation:
    """Describe an immutable calculation retained independently of the current cache."""

    result_id: str
    source_id: str
    critical_values: tuple[CriticalValueModel, ...]
    method: str = "linear-v1"

    @staticmethod
    def source_identity(distribution: LimitDistributionModel) -> str:
        """Fingerprint both the configured null identity and every statistic observation."""
        digest = hashlib.sha256(
            json.dumps(
                asdict(distribution.key), sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        )
        for value in distribution.results_statistics:
            digest.update(struct.pack("!d", float(value)))
        return digest.hexdigest()

    @classmethod
    def create(
        cls, distribution: LimitDistributionModel, values: tuple[CriticalValueModel, ...]
    ) -> "DistributionCalculation":
        """Identify a calculation by its exact source, bounds, and quantile convention."""
        if not values or any(
            value.distribution_key != distribution.key
            or value.monte_carlo_count != distribution.monte_carlo_count
            for value in values
        ):
            raise ValueError("Bounds must belong to the archived source")
        source_id = cls.source_identity(distribution)
        payload = {
            "source_id": source_id,
            "method": "linear-v1",
            "bounds": [
                (
                    str(item.significance_level),
                    item.alternative_type.value,
                    item.lower_value,
                    item.upper_value,
                )
                for item in values
            ],
        }
        result_id = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return cls(result_id, source_id, values)
