# Migrating to the typed API

The refactored API makes the choice of distribution parameterization explicit. When upgrading older code, update statistic construction, hypothesis construction, and imports together.

## Construct a goodness-of-fit statistic

Replace parameterless constructors or raw parameter dictionaries with a `ParameterValues` instance created by the appropriate distribution descriptor. The normal distribution's default parameterization takes a mean and a variance (not a standard deviation).

```python
from pysatl_criterion.distribution import NormalDistributionDescriptor
from pysatl_criterion.statistics.goodness_of_fit.continuous.normal import (
    KolmogorovSmirnovNormalityGofStatistic,
)

parameters = NormalDistributionDescriptor.DEFAULT.parse({"mean": 0.0, "var": 1.0})
statistic = KolmogorovSmirnovNormalityGofStatistic(parameters)
value = statistic.execute_statistic([0.1, 0.7, 0.5, 0.3])
```

Use the schema supported by the statistic. Do not fill unknown parameters with arbitrary defaults: fixed and estimated parameters can describe different null hypotheses.

## Construct a hypothesis

Pass one parameter object to `GoodnessOfFitHypothesis`. For the typed statistic compatibility check, use the same descriptor-derived parameter object rather than a plain dictionary.

```python
from pysatl_criterion.distribution import NormalDistributionDescriptor
from pysatl_criterion.statistics.hypothesis import GoodnessOfFitHypothesis

parameters = NormalDistributionDescriptor.DEFAULT.parse({"mean": 0.0, "var": 1.0})
hypothesis = GoodnessOfFitHypothesis(parameters)
assert hypothesis.parameters() == {"mean": 0.0, "var": 1.0}
```

Although the hypothesis constructor accepts dictionaries, the current typed statistic compatibility check requires a `ParameterValues` instance.

## Update imports and storage code

Distribution-specific goodness-of-fit statistics now reside in family packages below `pysatl_criterion.statistics.goodness_of_fit.continuous`. For example, import normality statistics from the `normal` family package as shown above.

The old `persistence.sqlalchemy.datastorage` and `persistence.models.base` modules are empty in the current source. Do not rely on them as compatibility adapters. Review the [persistent critical values guide](persistent-critical-values.md) and [loader guide](load/index.md) when migrating storage code; the correct replacement depends on the old operation.

## Multiple testing

The former classmethod interface has been replaced by typed procedure instances and result objects. See the existing [multiple testing migration guide](multiple_testing/index.md#migration-from-the-removed-api) for examples and the old-to-new name mapping.
