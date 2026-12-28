PYTHON ?= python3

.PHONY: downstream figures check

downstream:
	$(PYTHON) evaluation/aggregate_downstream.py

figures:
	$(PYTHON) analysis/mechanism/plot_bsweep_pilot.py --plot-only
	$(PYTHON) analysis/mechanism/plot_abs_score.py
	$(PYTHON) analysis/mechanism/plot_positivity_panels.py --plot-only
	$(PYTHON) analysis/mechanism/plot_cone_mechanism.py --plot-only
	$(PYTHON) analysis/mechanism/plot_group_contributions.py --plot-only
	$(PYTHON) analysis/mechanism/plot_corank_metrics.py --plot-only
	$(PYTHON) analysis/mechanism/analyze_rand_w.py --plot-only
	$(PYTHON) analysis/mechanism/analyze_diverse.py --plot-only
	$(PYTHON) analysis/mechanism/regen_figs_top2048.py
	$(PYTHON) capture/dsv41/plot_v41_mechanism_from_cache.py
	$(PYTHON) analysis/retrieval/plot_pareto.py
	$(PYTHON) analysis/retrieval/analyze_misa_baseline.py --plot-only
	$(PYTHON) analysis/system/plot_pareto_sweep.py
	$(PYTHON) analysis/system/plot_system_speedup.py
	$(PYTHON) analysis/system/plot_prefill_breakdown_rerun.py \
		--source results/system/prefill_breakdown_bs1_20260907_163134/16k_32k \
		--source results/system/prefill_breakdown_bs1_20260907_163134/64k \
		--source results/system/prefill_breakdown_bs1_20260907_163134/128k_256k \
		--output-dir figures

check:
	$(PYTHON) -m compileall -q analysis benchmarks evaluation runtime tests
	$(PYTHON) -m unittest discover -s tests -v
	$(PYTHON) benchmarks/dsv32/summarize_fig6b_quality.py --strict --quiet --check-only
	$(PYTHON) evaluation/aggregate_downstream.py
