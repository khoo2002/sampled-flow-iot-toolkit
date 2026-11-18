# Drift- and Sampling-Robust Lightweight Time-Series Deep Learning for IoT Device Identification and Anomaly Detection

Research code for identifying IoT devices from network traffic when the traffic
distribution drifts over time and when packets are sampled.

## Where everything runs

All Python, make and data-tooling commands run inside **WSL Ubuntu-22.04**,
never in the Windows Python. The project lives on the Windows drive and is
reachable from WSL as ..

## Commands

| Command | What it does |
|---|---|
| make setup | Create the environment and install the pinned dependencies (uv sync). |
| make test | Run the test suite (pytest). |
| make lint | Check style and formatting (ruff check + ruff format --check). |
| make download | Verify the Dryad archives, download the IPFIX records and write `data/raw/MANIFEST.md`. |
| make extract | Stream `pcaps.zip` and write the 7-day window to per-device per-day pcaps. |

`make download` and `make extract` expect `pcaps.zip`, `flows.zip` and
`device_pcap_summary.csv` in `data/raw/unsw_iotraffic/`.  Dryad blocks scripted
downloads, so `pcaps.zip` is fetched manually from
https://datadryad.org/dataset/doi:10.5061/dryad.w0vt4b94b.

## How to reproduce the final numbers

Development runs stay parallel (n_jobs=8). For the reported numbers, add
`--final` to `run_windows.py`, `run_long_horizon.py` or `run_accumulate.py`: it
sets `n_jobs=1` for every model (LightGBM also gets `deterministic: true`) and
writes every output with a `_final` tag, so the development files are never
overwritten. For example:

    wsl.exe -d Ubuntu-22.04 --cd '.' -- bash -lc \
      '~/.local/bin/uv run python scripts/run_windows.py --config configs/windows.yaml --final'

`make determinism` verifies the switches: it checks whether `n_meters=1` makes
NFStream reproducible and whether `n_jobs=1` makes the Random Forest
reproducible, and records the time cost of each in `results/determinism.md`.
Every runner also writes a `<summary>.meta.json` provenance sidecar (git commit,
package versions, seeds, full configs) next to its summary CSV.

## Running from Windows (Git Bash)

Prefix every command with the WSL launcher:

    wsl.exe -d Ubuntu-22.04 --cd '.' -- bash -lc 'make setup'

The same line works for make test and make lint.

## Environment

- Environment manager: **uv** (~/.local/bin/uv), Python **3.11**.
- The virtualenv is created **outside** the repository, at ~/.venvs/iotdrift,
  via UV_PROJECT_ENVIRONMENT. Keeping it on the native WSL disk (rather than
  /mnt/b) makes installs and imports much faster.
- Dependencies are pinned in pyproject.toml and frozen in uv.lock.
- PyTorch is the CPU-only build from https://download.pytorch.org/whl/cpu.
