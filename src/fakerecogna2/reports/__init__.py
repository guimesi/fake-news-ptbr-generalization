"""Relatório consolidado em Markdown e JSON; agregação das execuções por semente."""

from . import consolidated, five_runs
from .consolidated import (
    build_consolidated_report,
    build_final_table,
    build_manifest,
    build_results_json,
    print_classification_report,
)

__all__ = [
    "consolidated",
    "five_runs",
    "build_final_table",
    "print_classification_report",
    "build_manifest",
    "build_consolidated_report",
    "build_results_json",
]
