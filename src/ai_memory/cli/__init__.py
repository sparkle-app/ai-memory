"""Minimal stdlib CLI harness (`ai-memory`, 13 commands, docs/ARCHITECTURE.md §7.3)."""

from ai_memory.cli.main import build_parser, main, run_cli

__all__ = ["build_parser", "main", "run_cli"]
