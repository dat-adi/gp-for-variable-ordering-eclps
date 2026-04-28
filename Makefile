PYTHON   := uv run python3
CORPUS   := data/corpus/train_n30.json
TRACES   := data/corpus/traces_n30.json
HOLDOUT  := data/holdout/n30.json
CONFIG   := config.yaml

.PHONY: all corpus holdout holdout-all train train-fresh eval plots clean migrate clean-models

# ── Default: full pipeline ────────────────────────────────────────────────────
all: corpus holdout-all train eval

# ── Stage 1: generate training corpus + collect DSATUR traces ────────────────
$(TRACES): collect_traces.py solver_trace.ecl src/graph_gen.py src/solver.py $(CONFIG)
	$(PYTHON) collect_traces.py

$(CORPUS): $(TRACES)

corpus: $(TRACES)

# ── Stage 2: pre-generate holdout benchmark (run once, reused by evaluate.py) ─
$(HOLDOUT): $(CONFIG) src/graph_gen.py
	$(PYTHON) gen_holdout.py

holdout: $(HOLDOUT)

holdout-all: $(CONFIG) src/graph_gen.py
	$(PYTHON) gen_holdout.py --all-seeds
	$(PYTHON) gen_holdout.py --n-vertices 50 --all-seeds
	$(PYTHON) gen_holdout.py --n-vertices 100 --all-seeds
	$(PYTHON) evaluate.py --n-vertices 30
	$(PYTHON) evaluate.py --n-vertices 50
	$(PYTHON) evaluate.py --n-vertices 100
	$(PYTHON) bootstrap_ci.py --n-vertices 30 50 100
	$(MAKE) plots

# ── Generate paper figures from evaluation data ───────────────────────────────
plots:
	@mkdir -p papers/figures
	$(PYTHON) papers/plot_ratio_vs_n.py
	$(PYTHON) papers/plot_per_type.py
	$(PYTHON) papers/plot_bootstrap_ci.py

# ── Stage 3: run GP training → saves models/ + experiments/ ──────────────────
train: $(TRACES) $(CONFIG) train.py
	$(PYTHON) train.py --config $(CONFIG)

# ── Experiment A: fresh-corpus-per-generation variant ─────────────────────────
train-fresh: train.py config_fresh.yaml
	$(PYTHON) train.py --config config_fresh.yaml

# ── Evaluate latest model(s) on the holdout benchmark ────────────────────────
eval: $(HOLDOUT)
	$(PYTHON) evaluate.py $$(ls -t models/*.json 2>/dev/null | head -3 | tr '\n' ' ')

# ── Migrate old data layout to new corpus/ subdirectory ──────────────────────
migrate:
	@mkdir -p data/corpus
	@[ -f data/train_n30.json ] && mv data/train_n30.json data/corpus/train_n30.json && echo "Moved train_n30.json" || true
	@[ -f data/traces_n30.json ] && mv data/traces_n30.json data/corpus/traces_n30.json && echo "Moved traces_n30.json" || true

# ── Cleanup ───────────────────────────────────────────────────────────────────
clean:
	rm -f $(CORPUS) $(TRACES)
	rm -rf data/scratch/
	rm -rf data/holdout/

clean-models:
	rm -rf models/ experiments/
