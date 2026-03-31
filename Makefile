PYTHON   := python3
DATA_DIR := data

CORPUS   := $(DATA_DIR)/train_n30.json
TRACES   := $(DATA_DIR)/traces_n30.json
STATS    := $(DATA_DIR)/gp_stats.json
RESULTS  := $(DATA_DIR)/holdout_comparison.json

.PHONY: all clean

all: $(RESULTS)

# ── Stage 1: generate corpus + collect DSATUR traces ─────────────────────────
$(TRACES): trace_collector.py solver_trace.ecl graph_gen.py
	$(PYTHON) trace_collector.py

# train_n30.json is a side-effect of the same script
$(CORPUS): $(TRACES)

# ── Stage 2: run GP and evaluate on held-out graphs ──────────────────────────
$(RESULTS): gp_engine.py fitness.py gp_tree.py $(TRACES)
	$(PYTHON) gp_engine.py

# ── Cleanup ───────────────────────────────────────────────────────────────────
clean:
	rm -f $(CORPUS) $(TRACES) $(STATS) $(RESULTS) \
	      $(DATA_DIR)/solver_gp_*.ecl $(DATA_DIR)/solver_ff.ecl
