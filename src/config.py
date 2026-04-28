"""
src/config.py — Configuration dataclasses and YAML loader.

All hyperparameters live in config.yaml at the project root.
This module parses it into typed dataclasses so the rest of the
codebase has a single, navigable config object.

Usage:
    from src.config import Config
    cfg = Config.load()              # loads config.yaml
    cfg = Config.load("other.yaml")  # loads a different config
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class EvolutionConfig:
    pop_size: int = 150
    n_generations: int = 200
    tournament_k: int = 3
    p_crossover: float = 0.70
    p_subtree_mut: float = 0.20
    parsimony_coeff: float = 0.001
    n_islands: int = 3
    migration_interval: int = 25
    top_k_direct: int = 50
    convergence_var_threshold: float = 1e-5
    seed: int = 42


@dataclass
class TreeConfig:
    max_depth: int = 4
    max_tree_depth: int = 8
    erc_low: float = -5.0
    erc_high: float = 5.0
    erc_mutation_std: float = 0.5


@dataclass
class FitnessConfig:
    trace_heuristics: list = field(default_factory=lambda: ["dsatur", "first_fail"])
    type_weights: dict = field(
        default_factory=lambda: {"er": 0.40, "planted_partition": 0.40, "regular": 0.20}
    )
    # BT-based training fitness (replaces surrogate)
    bt_corpus_size: int = 12      # graphs used to evaluate fitness each generation
    bt_corpus_seed: int = 7777    # distinct from train/val/holdout seeds
    bt_timeout: int = 15          # ECLiPSe timeout per graph (seconds)
    bt_parsimony: float = 0.1     # BT penalty per tree node (tie-breaking)
    fresh_corpus: bool = False    # regenerate BT corpus each generation (disables cache)


@dataclass
class GraphConfig:
    phase_transition_ratio: float = 2.35
    regular_degree: int = 4
    regular_max_attempts: int = 2000


@dataclass
class CorpusConfig:
    n_vertices: int = 30
    n_graphs: int = 50
    seed: int = 42


@dataclass
class EvaluationConfig:
    val_n_graphs: int = 24
    val_seed: int = 8888
    holdout_n_graphs: int = 60
    holdout_seed: int = 9999


@dataclass
class PathConfig:
    eclipse_bin: str = "/home/datadi/Code/coursework/declarative_programming/eclipse/bin/x86_64_linux/eclipse"
    solver_template: str = "solver_trace.ecl"
    corpus_dir: str = "data/corpus"
    holdout_dir: str = "data/holdout"
    experiments_dir: str = "experiments"
    models_dir: str = "models"
    scratch_dir: str = "data/scratch"


@dataclass
class Config:
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    tree: TreeConfig = field(default_factory=TreeConfig)
    fitness: FitnessConfig = field(default_factory=FitnessConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    corpus: CorpusConfig = field(default_factory=CorpusConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    @classmethod
    def load(cls, path: str | Path = "config.yaml") -> "Config":
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(
            evolution=EvolutionConfig(**data.get("evolution", {})),
            tree=TreeConfig(**data.get("tree", {})),
            fitness=FitnessConfig(**data.get("fitness", {})),
            graph=GraphConfig(**data.get("graph", {})),
            corpus=CorpusConfig(**data.get("corpus", {})),
            evaluation=EvaluationConfig(**data.get("evaluation", {})),
            paths=PathConfig(**data.get("paths", {})),
        )
