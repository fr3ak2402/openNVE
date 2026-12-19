"""Workflows: freely configurable chains of steps (source -> processing steps -> sink), run in threads.

See engine.py for the configuration format and steps.py for the built-in steps.
"""

from .engine import (
    StepStatistics,
    Workflow,
    WorkflowConfig,
    load_workflow,
    load_workflow_config,
    load_workflow_configs,
    save_workflow_configs,
    workflow_configs_from_data,
)
from .benchmark import available_settings, benchmark_workflow, benchmark_workflow_report
from .item import WorkItem
from .steps import Step, StepContext, list_steps, register_step, sub_window, window_bounds
from .thresholds import analyze_tile_thresholds, tile_thresholds_report
from .tile_filter import TileFilter, tile_features, tile_filter_report, train_tile_filter

__all__ = [
    "TileFilter",
    "analyze_tile_thresholds",
    "available_settings",
    "benchmark_workflow",
    "benchmark_workflow_report",
    "Step",
    "StepContext",
    "StepStatistics",
    "WorkItem",
    "Workflow",
    "WorkflowConfig",
    "list_steps",
    "tile_features",
    "tile_filter_report",
    "tile_thresholds_report",
    "train_tile_filter",
    "load_workflow",
    "load_workflow_config",
    "load_workflow_configs",
    "register_step",
    "save_workflow_configs",
    "sub_window",
    "window_bounds",
    "workflow_configs_from_data",
]
