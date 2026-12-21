# Reproducibility

## Environment

- Python >= 3.10 (`numpy`, `scipy`, `networkx`, `pandas`, `matplotlib`, `pytest`)
- Eclipse SUMO >= 1.16 (`sumo`, `netconvert`, `traci`, `sumolib`)

## Commands

~~~bash
pip install -e ".[sumo,dev]"
pytest
rcc-smoke --out results/smoke
rcc-sync-carla --out results/carla_sync.json
rcc-run --mode quick --out results/quick
rcc-run --run-all --out results/full
~~~

All outputs are deterministically seeded (`configs/default.json`) with checkpointed atomic CSV rows (`all_runs.csv`) supporting safe resume.
