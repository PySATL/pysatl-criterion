# Persistent distributions and critical values

`DistributionService` is the shared entry point for a critical-value experiment
and `CriticalValueDecisionMethod`. It reuses the existing limit-distribution
resolvers, critical-value calculators, stores, and unit of work. Preparing bounds
does not require an observed sample or a call to `GoodnessOfFitTest.test()`.

```python
from decimal import Decimal
from functools import partial

from pysatl_criterion.distribution import NormalDistributionDescriptor
from pysatl_criterion.hypothesis_testing.distribution_service import DistributionService
from pysatl_criterion.hypothesis_testing.goodness_of_fit_test.goodness_of_fit_test import (
    CriticalValueDecisionMethod,
    GoodnessOfFitTest,
)
from pysatl_criterion.hypothesis_testing.limit_distribution import (
    MonteCarloLimitDistributionResolver,
)
from pysatl_criterion.persistence.sqlalchemy.database import AlchemyDatabase
from pysatl_criterion.persistence.sqlalchemy.unit_of_work import AlchemyUnitOfWork
from pysatl_criterion.statistics.goodness_of_fit.continuous.normal import (
    ShapiroWilkNormalityGofStatistic,
)

database = AlchemyDatabase("sqlite:///criterion.sqlite")
try:
    database.init()
    service = DistributionService(partial(AlchemyUnitOfWork, database.session_factory))
    statistic = ShapiroWilkNormalityGofStatistic(NormalDistributionDescriptor.DEFAULT.parse({}))
    calculation = service.resolve_critical_values(
        statistic,
        100,
        [Decimal("0.05"), Decimal("0.01")],
        resolver=MonteCarloLimitDistributionResolver(10_000, seed=42),
    )
    # Save this small identifier in an experiment's execution record.
    saved_result_id = calculation.result_id
    method = CriticalValueDecisionMethod(provider=service)
    result = GoodnessOfFitTest(statistic).test(list(range(100)), 0.05, method)
    historical_bounds = service.get_result(saved_result_id)
    historical_population = service.get_result_distribution(saved_result_id)
finally:
    database.dispose()
```

## Resolver composition and reuse

A resolver passed to `resolve_critical_values` is always invoked. It defines the
source policy; this may be a storage-first composite or a deliberately requested
simulation. Without a resolver, the service reads existing storage and fails
explicitly when the source is absent. A constructor-supplied `resolver=` is used
when no per-call resolver is supplied, including requests from the decision method.

`PersistingLimitDistributionResolver(resolver, service)` decorates any existing
resolver. It validates and publishes the population through `DistributionService`,
which invalidates derived cache entries atomically. It then rereads storage and
returns the authoritative population. A rejected equal-count or smaller write
never supplies unaccepted local statistics to the critical-value calculation.
The service uses this same decorator internally; applications can also compose
it after `StorageLimitDistributionResolver` using `CompositeLimitDistributionResolver`.
Resolver absence (`None`) and exceptions are propagated, not hidden by fallback.

The current catalog still accepts only strictly larger simulation counts for a
configured distribution identity. The simulation seed controls generation; it is
not an extra dimension in that catalog identity. To require a different seeded
population even when storage already has a larger one requires a separate source
selection policy; do not assume requested simulations were accepted. The returned
source fingerprint and actual simulation count identify the population used.

## Historical results

`distribution_versions` retains immutable source populations by SHA-256 of the
configured distribution key and all statistic observations. Equal counts alone
are not treated as source identity. `distribution_calculations` retains bounds,
levels, alternative, and quantile convention for each exact calculation.
Multiple level sets can reference the same source version without duplicating
its compressed array. Existing current catalog tables and their APIs remain.

`get_result(result_id)` reads compact historical bounds without decoding the
source blob, performing Monte Carlo, or recalculating quantiles. A later catalog
replacement and cache invalidation do not change this result. Use
`get_result_distribution(result_id)` only when the full archived source is needed.
Database initialization adds the two missing tables; it does not rewrite existing
catalog rows. Backends implementing `IUnitOfWork` must supply
`distribution_calculations` for the new persistent calculation API; existing
single-level `get_critical_value` and save APIs do not require this extension.

## Memory and reproducibility

The resolver contract still returns a complete `list[float]`. This change bounds
that existing model rather than introducing streaming storage or resumable Monte
Carlo. The persistent service accepts `minimum_statistics` and `max_statistics`
(default 1 and 100000). SQLAlchemy checks source count metadata before decoding
stored populations, and returned resolver values are checked before publication.
A custom resolver must limit its own allocation before returning values.

`MonteCarloLimitDistributionResolver(..., seed=...)` uses a local NumPy generator
and leaves the global random state untouched. Repeating a seeded request with the
same statistic and generator reproduces its observations. `generator_factory=`
can supply an alternative implementation for the same null hypothesis; validating
that custom generator's scientific compatibility remains the caller's responsibility.
Unseeded calls retain their existing random-state behavior.

Quantile calculations use the existing corrected calculators: linear empirical
quantiles over all observations, including repeated values. Restarting an
interrupted simulation still starts that simulation again; completed saved sources
and bounds can be reused. Per-observation checkpoints, parallel simulation, and
streaming quantile storage are separate extensions, not implied by this API.
