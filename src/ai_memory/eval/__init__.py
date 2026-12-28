"""Personal replay benchmark engine (`ai-memory eval`, docs/EVAL_BENCHMARK.md).

Strictly isolated from Git repository and active user profile (`my_profile`).
All personal datasets, cuts, SQLite checkpoints, and versioned run reports live
under `<benchmarks_dir>/<suite_id>/` (default `%LOCALAPPDATA%\\ai-memory\\benchmarks`).
"""

from __future__ import annotations

from ai_memory.eval.checkpoints import (
    build_checkpoints,
    compute_archivist_fingerprint,
    ensure_pending_cache,
)
from ai_memory.eval.dataset import (
    CaseDistanceInfo,
    EvalCase,
    EvalDataset,
    EvidenceRef,
    L0SeedRule,
    ParsedCorpus,
    ReferenceAftermath,
    SourceSpec,
    generate_cuts,
    load_dataset,
    validate_dataset_and_parse,
)
from ai_memory.eval.paths import (
    collect_release_metadata,
    get_default_benchmarks_dir,
    list_suite_runs,
    list_suites,
    resolve_suite_dir,
    sanitize_config_snapshot,
    validate_eval_id,
)
from ai_memory.eval.runner import (
    read_checkpoint_node_detail,
    run_eval,
)
from ai_memory.eval.scoring import (
    compare_runs,
    compute_fact_coverage,
    evaluate_case_result,
)
from ai_memory.eval.sweep import (
    ALLOWED_SWEEP_PARAMS,
    list_sweeps,
    load_sweep,
    run_1d_sweep,
)

__all__ = [
    "ALLOWED_SWEEP_PARAMS",
    "CaseDistanceInfo",
    "EvalCase",
    "EvalDataset",
    "EvidenceRef",
    "L0SeedRule",
    "ParsedCorpus",
    "ReferenceAftermath",
    "SourceSpec",
    "build_checkpoints",
    "collect_release_metadata",
    "compare_runs",
    "compute_archivist_fingerprint",
    "compute_fact_coverage",
    "ensure_pending_cache",
    "evaluate_case_result",
    "generate_cuts",
    "get_default_benchmarks_dir",
    "list_suite_runs",
    "list_suites",
    "list_sweeps",
    "load_dataset",
    "load_sweep",
    "read_checkpoint_node_detail",
    "resolve_suite_dir",
    "run_1d_sweep",
    "run_eval",
    "sanitize_config_snapshot",
    "validate_dataset_and_parse",
    "validate_eval_id",
]
