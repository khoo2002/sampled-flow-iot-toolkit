# --- Environment ---------------------------------------------------------
# The virtualenv lives on the native WSL disk (not /mnt/b) for speed.
export UV_PROJECT_ENVIRONMENT := $(HOME)/.venvs/iotdrift
UV ?= $(HOME)/.local/bin/uv

# Long-horizon flow export parallelism: 6 of 12 threads (each job uses ~1 core and < 1 GB).
JOBS ?= 6

# Directory holding the config files.  Point it at a generated mirror
# (configs/final or configs/final_bernoulli, see final-configs) to run the
# frozen final settings: `make windows CONFIG_DIR=configs/final`.
CONFIG_DIR ?= configs

.PHONY: registry setup test lint format final-configs bernoulli-configs download extract smoke flows crosscheck sanity baseline windows rules-report train-rate-report coverage-fit long long-smoke sweep sweep-report availability design extract-long flows-long-1 flows-long-sampled sanity-long flows-scaled flows-long-scaled ablations accumulate accumulators accumulators-long round5-episodes round5-auc round5-long round5-gru round5-sweep7 round5-saidi-diag round5-saidi-services round5-followup paper-round5 saidi gru-accumulator determinism diff-vs-dev bernoulli-report paper-numbers paper-figures paper-figures-dev paper-tables paper-assets

# Create (or refresh) the uv virtualenv and install the pinned dependencies.
setup:
	$(UV) sync --python 3.11

# Run the test suite.
test:
	$(UV) run pytest -q

# Check lint rules and formatting without modifying any file.
lint:
	$(UV) run ruff check . && $(UV) run ruff format --check .

# Auto-fix lint issues and reformat the source tree.
format:
	$(UV) run ruff format . && $(UV) run ruff check --fix .

# Generate the final-run config mirror: same file names under configs/final/,
# reading/writing results/final/ and data/interim/final/, n_meters=1, RF n_jobs=1.
final-configs:
	$(UV) run python scripts/make_config_mirror.py --out configs/final --results results/final --interim data/interim/final --n-meters 1 --n-jobs 1

# Bernoulli 1-in-N variant of the final configs (F3 sensitivity).
bernoulli-configs:
	$(UV) run python scripts/make_config_mirror.py --out configs/final_bernoulli --results results/final/bernoulli --interim data/interim/final_bernoulli --sampling-mode bernoulli --n-meters 1 --n-jobs 1

# Verify the Dryad archives, download the IPFIX records and write MANIFEST.md.
download:
	$(UV) run python scripts/download.py --config $(CONFIG_DIR)/data.yaml

# Stream pcaps.zip and write the 7-day window to per-device per-day pcaps.
extract:
	$(UV) run python scripts/extract_window.py --config $(CONFIG_DIR)/data.yaml

# Stream pcaps.zip once and extract every long-horizon day (Task G part 2).
extract-long:
	$(UV) run python scripts/extract_long.py --config $(CONFIG_DIR)/data.yaml

# Sample each day at every rate and export NFStream flow parquet files.
flows:
	$(UV) run python scripts/export_flows.py --config $(CONFIG_DIR)/data.yaml

# Export the long-horizon flows at 1:1 only (Task G part 2).
flows-long-1:
	$(UV) run python scripts/export_flows.py --config $(CONFIG_DIR)/data.yaml --long --rates 1 --jobs $(JOBS)

# Export the long-horizon flows at the sampled rates (Task G part 2).
flows-long-sampled:
	$(UV) run python scripts/export_flows.py --config $(CONFIG_DIR)/data.yaml --long --rates 10,100,1000 --jobs $(JOBS)

# Export the 7-day flows with the scaled timeouts (Task H ablation).
flows-scaled:
	$(UV) run python scripts/export_flows.py --config $(CONFIG_DIR)/data.yaml --timeout-mode scaled

# Export the long-horizon flows with the scaled timeouts (Task H ablation).
flows-long-scaled:
	$(UV) run python scripts/export_flows.py --config $(CONFIG_DIR)/data.yaml --long --timeout-mode scaled --rates 1,10,100,1000 --jobs $(JOBS)

# Write the long-horizon sampling sanity report (Task G part 2).
sanity-long:
	$(UV) run python scripts/sampling_sanity_long.py --config $(CONFIG_DIR)/data.yaml

# Cross-check softflowd's sampled flow count against NFStream for the sanity day.
crosscheck:
	$(UV) run python scripts/softflowd_crosscheck.py --config $(CONFIG_DIR)/data.yaml

# Write the sampling sanity report from the exported flow parquet files.
sanity:
	$(UV) run python scripts/sampling_sanity.py --config $(CONFIG_DIR)/data.yaml

# Run the Task D Random Forest / LightGBM baselines.
baseline:
	$(UV) run python scripts/run_baseline.py --config $(CONFIG_DIR)/baseline.yaml

# Score every sampling rate on the same set of (device, time-window) pairs.
windows:
	$(UV) run python scripts/run_windows.py --config $(CONFIG_DIR)/windows.yaml

# Write the Task J-c window-rule report from the saved window summaries.
rules-report:
	$(UV) run python scripts/rules_report.py --config $(CONFIG_DIR)/rules_report.yaml

# Write the Task M-a train-on-1:1 vs train-on-same-rate report (results/train_rate_report.md).
train-rate-report:
	$(UV) run python scripts/train_rate_report.py --config $(CONFIG_DIR)/train_rate_report.yaml

# Evidence-accumulation go/no-go test (Task P0-2).
accumulate:
	$(UV) run python scripts/run_accumulate.py --config $(CONFIG_DIR)/accumulate.yaml

# Task L-a: calibration + statistical accumulators on episodes (export timing).
accumulators:
	$(UV) run python scripts/run_accumulators.py --config $(CONFIG_DIR)/accumulators.yaml

# Task L-b: fixed window vs first flow vs SPRT on the long horizon.
accumulators-long:
	$(UV) run python scripts/run_accumulators_long.py --config $(CONFIG_DIR)/accumulators_long.yaml

# Round 5 (R5-1a): adaptive non-SPRT baselines (first-k, first+tau, Saidi-style) on the
# Task L 7-day episodes, with per-episode dumps and the Task L acceptance check.
round5-episodes:
	$(UV) run python scripts/run_round5_episodes.py --config configs/round5_episodes.yaml

# Round 5 (R5-1b): the same adaptive baselines on the Task L-b LONG-HORIZON
# episodes, with per-episode dumps and the Task L-b acceptance check.
round5-long:
	$(UV) run python scripts/run_round5_long.py --config configs/round5_long.yaml

# Round 5 (R5-3): anytime macro-F1 AUC (log t), paired stratified bootstrap and
# T_0.9 / T_0.8 from the R5-1a/b dumps (SETUP=7day|long|both).
SETUP ?= both
round5-auc:
	$(UV) run python scripts/run_round5_auc.py --config configs/round5_auc.yaml --setup $(SETUP)

# Task M-b: Saidi-style rule baseline (simplified Saidi et al., IMC 2020).
saidi:
	$(UV) run python scripts/run_saidi.py --config $(CONFIG_DIR)/saidi.yaml

# Task O: compact learned accumulator (GRU) on the Task L episodes.
gru-accumulator:
	$(UV) run python scripts/run_gru_accumulator.py --config $(CONFIG_DIR)/gru_accumulator.yaml

# Fit the coverage theory against the cached packet table (Task P0-1).
coverage-fit:
	$(UV) run python scripts/coverage_fit.py --config $(CONFIG_DIR)/theory.yaml

# Check NFStream / Random Forest determinism and write results/determinism.md.
determinism:
	$(UV) run python scripts/nfstream_determinism.py --config $(CONFIG_DIR)/determinism.yaml

# Diff every paper headline number between the dev results and the final re-run.
diff-vs-dev:
	$(UV) run python scripts/diff_vs_dev.py --config configs/diff_vs_dev.yaml

# F3: systematic vs Bernoulli (random) 1-in-N sampling sensitivity report.
bernoulli-report:
	$(UV) run python scripts/bernoulli_report.py --config configs/bernoulli_report.yaml

# F2a: resolve every paper number (paper/numbers.yaml) against results/final/.
paper-numbers:
	$(UV) run python scripts/paper_numbers.py --config configs/paper_numbers.yaml

# F2b: render the paper figures in one style from the FINAL results into
# paper/figures (figures are the paper's assets, so they live in the repo).
paper-figures:
	$(UV) run python scripts/paper_figures.py --config configs/paper_figures.yaml
	$(UV) run python scripts/paper_fig4_oos.py --theory results/final/theory --out paper/figures/fig4_coverage_theory.pdf

# F2b dev: the same figures from the DEV results into /tmp, for quick inspection.
paper-figures-dev:
	$(UV) run python scripts/paper_figures.py --config configs/paper_figures.yaml \
		--results-root results --out-dir /tmp/paper_figs_dev

# F2c: the paper tables (CSV + booktabs LaTeX) from the FINAL results.
paper-tables:
	$(UV) run python scripts/paper_tables.py --config configs/paper_tables.yaml

# F2: every paper asset (numbers registry, figures, tables) from results/final.
# Registry: hand-kept base + every generator (scripts/build_registry.py), then resolve values + LaTeX macros.
registry:
	$(UV) run python scripts/build_registry.py

paper-assets: registry paper-figures paper-tables paper-round5

# Run the Task I long-horizon baselines (train month, +0 and four test weeks).
long:
	$(UV) run python scripts/run_long_horizon.py --config $(CONFIG_DIR)/long_horizon.yaml

# The same runner on the 7-day data; writes everything under results/smoke/.
long-smoke:
	$(UV) run python scripts/run_long_horizon.py --config $(CONFIG_DIR)/long_horizon_smoke.yaml

# Run the Task K window-length x rate x horizon sweep (per-window predictions).
sweep:
	$(UV) run python scripts/run_sweep.py --config $(CONFIG_DIR)/sweep.yaml

# Write the Task K-b sweep report (decomposition, bootstrap CIs, figures).
sweep-report:
	$(UV) run python scripts/sweep_report.py --config $(CONFIG_DIR)/sweep_report.yaml

# Run the Task H ablations and write results/ablation_report.md.
ablations:
	$(UV) run python scripts/run_ablations.py --config $(CONFIG_DIR)/ablations.yaml

# Write the device x day availability matrix, long-form CSV and heatmap (Task G).
availability:
	$(UV) run python scripts/availability.py --config $(CONFIG_DIR)/long_horizon.yaml

# Search for the long-horizon train/test-week design and write the report (Task G).
design:
	$(UV) run python scripts/propose_long_horizon.py --config $(CONFIG_DIR)/long_horizon.yaml

# End-to-end smoke pipeline on the 7-day window. Every step skips outputs that
# already exist, so this is fast once the data pipeline has run once.
smoke: extract flows sanity baseline
	@echo "smoke pipeline complete"

# Round 5 (R5-3, decision 2): Task O GRU re-train with per-episode dumps (outputs round5/gru/).
round5-gru:
	$(UV) run python scripts/run_round5_gru.py --config configs/round5_gru.yaml

# Round 5 (R5-2): window-length sweep on the 7-day setup + Task K decomposition / bootstrap.
round5-sweep7:
	$(UV) run python scripts/run_sweep_7day.py --config configs/round5_sweep7.yaml
	$(UV) run python scripts/sweep_report.py --config configs/round5_sweep7_report.yaml

# Round 5 (R5-4): Saidi-style rule diagnosis (why 1:1 < 1:100).
round5-saidi-diag:
	$(UV) run python scripts/saidi_diagnosis.py --config configs/final/saidi.yaml

# Round 5 (R5-5): Round 5 paper figures (fig1b/2b/5b/6b) and tables (AUC, T thresholds).
paper-round5:
	$(UV) run python scripts/paper_round5.py

# Round 5 follow-up (owner item 4): Saidi-style arm without shared services (NTP/DNS ports, shared IPs).
round5-saidi-services:
	$(UV) run python scripts/run_saidi_services.py --config configs/final/saidi.yaml

# Round 5 follow-up (owner items 2, 3): lower SPRT thresholds; guard-off (boundary_policy keep) sensitivity.
round5-followup:
	$(UV) run python scripts/run_accumulators.py --config configs/round5_sprt_low.yaml
	$(UV) run python scripts/run_accumulators.py --config configs/round5_guardoff/accumulators.yaml --rates 1 10
	$(UV) run python scripts/run_sweep_7day.py --config configs/round5_guardoff/sweep7.yaml
	$(UV) run python scripts/sweep_report.py --config configs/round5_guardoff/sweep7_report.yaml
	$(UV) run python scripts/run_saidi.py --config configs/round5_guardoff/saidi.yaml
