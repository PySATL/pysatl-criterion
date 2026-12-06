# PySATL Criterion

[![Pysatl_criterion CI](https://github.com/PySATL/pysatl-criterion/workflows/PySATL%20CI/badge.svg)](https://github.com/PySATL/pysatl-criterion/actions)
[![Coverage Status](https://coveralls.io/repos/github/PySATL/pysatl-criterion/badge.svg?branch=main)](https://coveralls.io/github/PySATL/pysatl-criterion?branch=main)
[![Documentation](https://readthedocs.org/projects/pysatl-criterion/badge)](https://pysatl-criterion.readthedocs.io)

This repository contains a collection of Python scripts and modules for performing various statistical tests. These tests are designed to help you analyze data, make inferences, and draw conclusions based on statistical methods. The repository is organized to be easy to use, modular, and extensible.

## Installation
To use this repository, you need Python 3.10, 3.11, or 3.12 and Poetry 2.4.1. You can install the required dependencies by following these steps:

Clone the repository:

```bash
git clone https://github.com/PySATL/pysatl-criterion.git
```

Install dependencies:

```bash
cd pysatl-criterion
poetry sync --only main
```
You're all set! You can now import and use the statistical tests in your Python scripts.

### SQLite and optional PostgreSQL support

The base package includes computation and SQLAlchemy/SQLite storage, without a
PostgreSQL driver:

```bash
pip install pysatl-criterion
```

For PostgreSQL, select the `postgres` extra:

```bash
pip install "pysatl-criterion[postgres]"
# From a source checkout:
poetry sync --only main --extras postgres
```

This extra installs `psycopg2`, built against the system `libpq`. Building requires
a C compiler, Python development headers, and PostgreSQL development headers with
`pg_config` on PATH. On Debian/Ubuntu these are typically `build-essential`,
`python3-dev`, and `libpq-dev`. Runtime environments need `libpq` (usually `libpq5`);
its development headers and the compiler are needed only during the build.

Use `postgresql://user:password@host/database` or the explicit
`postgresql+psycopg2://user:password@host/database` SQLAlchemy URL. A missing driver
raises an error when selecting PostgreSQL; public imports, statistics, and SQLite
do not require this extra.

Alternatively, install the base package and `psycopg2-binary` manually if a
self-contained driver wheel is preferable. Do not combine this alternative with
the `postgres` extra: both distributions install the same `psycopg2` module.
The package never installs or substitutes drivers during execution.

Applications distributing a full Docker image can include the `postgres` extra
at build time, so their users only need to configure the PostgreSQL connection.
In a multi-stage image, compile with `libpq-dev` in the builder and retain `libpq5`
in the runtime image.

## PySATL Criterion module usage example:

Statistic calculation example:
```python
from pysatl_criterion.distribution import NormalDistributionDescriptor

# import needed criterion from pysatl_criterion
from pysatl_criterion.statistics import KolmogorovSmirnovNormalityGofStatistic


# make a criterion object
statistic = KolmogorovSmirnovNormalityGofStatistic(
    NormalDistributionDescriptor.DEFAULT.parse({"mean": 0, "var": 1})
)

# initialize test data
x = [0.1, 0.7, 0.5, 0.3]

# then run algorithm
result = statistic.execute_statistic(x)

# print the results
print(f"Statistic result: {result}")
# output:
# Statistic result: 0.539827837277029
```

## Documentation
We invite you to read the bot documentation to ensure you understand how the PySATL Criterion lib is working.

Please find the complete documentation on the [PySATL Criterion website](https://pysatl-criterion.readthedocs.io/en/latest/).

## Support
### [Bugs / Issues](https://github.com/PySATL/pysatl-criterion/issues?q=is%3Aissue)

If you discover a bug in the PySATL criterion lib, please
[search the issue tracker](https://github.com/PySATL/pysatl-criterion/issues?q=is%3Aissue)
first. If it hasn't been reported, please
[create a new issue](https://github.com/PySATL/pysatl-criterion/issues/new/choose) and
ensure you follow the template guide so that the team can assist you as
quickly as possible.

For every [issue](https://github.com/PySATL/pysatl-criterion/issues/new/choose) created, kindly follow up and mark satisfaction or reminder to close issue when equilibrium ground is reached.

--Maintain github's [community policy](https://docs.github.com/en/site-policy/github-terms/github-community-code-of-conduct)--

### [Feature Requests](https://github.com/PySATL/pysatl-criterion/labels/enhancement)

Have you a great idea to improve the bot you want to share? Please,
first search if this feature was not [already discussed](https://github.com/PySATL/pysatl-criterion/labels/enhancement).
If it hasn't been requested, please
[create a new request](https://github.com/PySATL/pysatl-criterion/issues/new/choose)
and ensure you follow the template guide so that it does not get lost
in the bug reports.

### [Pull Requests](https://github.com/PySATL/pysatl-criterion/pulls)

Feel like the PySATL criterion lib is missing a feature? We welcome your pull requests!

Please read the
[Contributing document](https://github.com/PySATL/pysatl-criterion/blob/main/CONTRIBUTING.md)
to understand the requirements before sending your pull-requests.

Coding is not a necessity to contribute - maybe start with improving the documentation?
Issues labeled [good first issue](https://github.com/PySATL/pysatl-criterion/labels/good%20first%20issue) can be good first contributions, and will help get you familiar with the codebase.

**Note** before starting any major new feature work, *please open an issue describing what you are planning to do*. This will ensure that interested parties can give valuable feedback on the feature, and let others know that you are working on it.

**Important:** Always create your PR against the `develop` branch, not `stable`.


## Software requirements
- Python >= 3.10, < 3.13
- [Poetry 2.4.1](https://python-poetry.org/docs/)
- [git](https://git-scm.com/book/en/v2/Getting-Started-Installing-Git)


## Development

Install the locked development environment, including lint, test, and documentation tools:

```bash
poetry check --lock
poetry sync --with dev
```

Run checks through Poetry so local development and CI use the same tool versions:

```bash
poetry run ruff check .
poetry run ruff format --check .
poetry run mypy src/pysatl_criterion tests
poetry run pytest --random-order
poetry run pytest --random-order --cov=pysatl_criterion --cov-report=term-missing
```

Dependencies are defined in `pyproject.toml`; commit `poetry.lock` with dependency changes.
Use `poetry add --group lint`, `--group test`, or `--group docs` for development dependencies.
The `dev` group includes all three groups. CI checks lockfile consistency before installation.

For documentation only:

```bash
poetry sync --only docs --no-root
poetry run mkdocs build
```

## Pre-commit

Install pre-commit hooks:

```shell
poetry run pre-commit install
```

Starting manually:

```shell
poetry run pre-commit run --all-files --color always --verbose --show-diff-on-failure
```

## License

This project is licensed under the terms of the **Apache License 2.0** license. See the [LICENSE](LICENSE) for more information.

See [persistent critical-value calculations](docs/persistent-critical-values.md) for
the shared experiment/test API, resolver composition, and historical result reads.
