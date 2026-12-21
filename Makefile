PY ?= $(shell command -v python3 || command -v python)

.PHONY: install test smoke quick run-all sync-carla report figures clean

install:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest

smoke:
	$(PY) -m rcc.cli smoke --out results/smoke

quick:
	$(PY) -m rcc.cli run --mode quick --out results/quick

run-all:
	$(PY) -m rcc.cli run --mode full --out results/full

sync-carla:
	$(PY) -m rcc.cli sync-carla --out results/carla_sync.json

report:
	$(PY) -m rcc.cli report --in results/full --out results/REPORT.md

figures:
	$(PY) -m rcc.cli figures --in results/full --out results/figures

clean:
	rm -rf results/tmp results/nets results/routes
