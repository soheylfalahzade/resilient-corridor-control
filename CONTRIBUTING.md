# Contributing

1. Fork the repository and create a feature branch.
2. Install development dependencies: `pip install -e ".[dev]"`.
3. Ensure unit tests pass: `pytest -m "not sumo"`, and run `pytest` when SUMO is available.
4. Verify end-to-end setup with `rcc-smoke`.
