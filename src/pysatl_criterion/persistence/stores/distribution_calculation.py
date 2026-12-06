"""Persistence contract for historical distribution calculations."""

from abc import ABC, abstractmethod

from pysatl_criterion.persistence.models.distribution_calculation import DistributionCalculation
from pysatl_criterion.persistence.models.limit_distribution import LimitDistributionModel


class IDistributionCalculationStorage(ABC):
    """Keep immutable results addressable after current catalog entries are replaced."""

    @abstractmethod
    def insert(self, result: DistributionCalculation, source: LimitDistributionModel) -> None:
        """Save an immutable calculation and its source in the caller's transaction."""

    @abstractmethod
    def get(self, result_id: str) -> DistributionCalculation | None:
        """Read compact bounds without decoding the source population."""

    @abstractmethod
    def get_distribution(self, result_id: str) -> LimitDistributionModel | None:
        """Read the exact archived population used by a calculation."""
