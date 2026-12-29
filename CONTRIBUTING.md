# Contributing

This is a small research codebase; issues and pull requests are welcome.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\pip install -e .[dev]
```

## Running the tests

```powershell
.venv\Scripts\python -m pytest -m "not slow"   # fast suite (used in CI)
.venv\Scripts\python -m pytest                 # full suite, including slow tests
```

## Linting

```powershell
.venv\Scripts\ruff check src tests
```

Please keep tests passing and add a test with any change that touches the
physics. Do not weaken an existing test to make it pass.
