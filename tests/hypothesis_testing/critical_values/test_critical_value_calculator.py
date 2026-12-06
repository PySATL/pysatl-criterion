import pytest

from pysatl_criterion.hypothesis_testing.critical_values.calculator import (
    critical_value_calculator as calculators,
)
from pysatl_criterion.hypothesis_testing.critical_values.calculator.model import (
    CriticalValueCalculator,
)


@pytest.mark.parametrize(
    ("calculator", "significance_level", "expected_critical_value"),
    [
        (calculators.LeftCriticalValueCalculator(), 0.25, 1.75),
        (calculators.RightCriticalValueCalculator(), 0.25, 3.25),
        (calculators.TwoSidedCriticalValueCalculator(), 0.5, (1.75, 3.25)),
    ],
)
def test_critical_value_calculators_return_expected_values(
    calculator: CriticalValueCalculator[float] | CriticalValueCalculator[tuple[float, float]],
    significance_level: float,
    expected_critical_value: float | tuple[float, float],
) -> None:
    limit_distribution = [1.0, 2.0, 3.0, 4.0]

    critical_value = calculator.calculate(limit_distribution, significance_level)

    assert critical_value == pytest.approx(expected_critical_value)


def test_critical_value_calculator_is_abstract() -> None:
    with pytest.raises(TypeError):
        CriticalValueCalculator()  # type: ignore[abstract]


@pytest.mark.parametrize(
    ("calculator", "significance_level", "expected"),
    [
        (calculators.LeftCriticalValueCalculator(), 0.75, 0.25),
        (calculators.RightCriticalValueCalculator(), 0.25, 0.25),
        (calculators.TwoSidedCriticalValueCalculator(), 0.5, (0.0, 0.25)),
    ],
)
@pytest.mark.parametrize("observations", [[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]])
def test_critical_values_preserve_observation_multiplicities(
    calculator: CriticalValueCalculator[float] | CriticalValueCalculator[tuple[float, float]],
    significance_level: float,
    expected: float | tuple[float, float],
    observations: list[float],
) -> None:
    original = observations.copy()
    assert calculator.calculate(observations, significance_level) == pytest.approx(expected)
    assert observations == original


@pytest.mark.parametrize("observations", [[2.0], [2.0, 2.0, 2.0]])
def test_constant_distributions_have_constant_bounds(observations: list[float]) -> None:
    assert calculators.LeftCriticalValueCalculator().calculate(observations, 0.05) == 2.0
    assert calculators.RightCriticalValueCalculator().calculate(observations, 0.05) == 2.0
    assert calculators.TwoSidedCriticalValueCalculator().calculate(observations, 0.05) == (2.0, 2.0)
