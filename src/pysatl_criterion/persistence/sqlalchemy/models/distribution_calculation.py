"""Append-only source versions and critical-value calculation snapshots."""

from sqlalchemy import ForeignKey, String, UnicodeText
from sqlalchemy.orm import Mapped, mapped_column

from pysatl_criterion.persistence.sqlalchemy.base import Base
from pysatl_criterion.persistence.sqlalchemy.types import CompressedFloatArray


class DistributionVersionORM(Base):
    """Retain each distinct source population once, independently of the live catalog."""

    __tablename__ = "distribution_versions"
    source_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    identity_json: Mapped[str] = mapped_column(UnicodeText)
    monte_carlo_count: Mapped[int]
    results_statistics: Mapped[list[float]] = mapped_column(CompressedFloatArray())


class DistributionCalculationORM(Base):
    """Retain compact bounds for one immutable source and set of significance levels."""

    __tablename__ = "distribution_calculations"
    result_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_id: Mapped[str] = mapped_column(ForeignKey("distribution_versions.source_id"))
    bounds_json: Mapped[str] = mapped_column(UnicodeText)
    method: Mapped[str] = mapped_column(String(64))
