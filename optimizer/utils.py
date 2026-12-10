#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Optimizer Utilities

Shared helper functions used across optimizer modules.
"""

from copy import deepcopy
from typing import Dict


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base dict (non-mutating).

    Both base and override values are deep-copied so the returned dict
    shares NO references with either input.  This prevents cross-
    contamination when merging different overrides into the same cached
    base config across Optuna trials.

    Args:
        base: Base dictionary (not mutated).
        override: Override dictionary (not mutated).

    Returns:
        New dict with override values merged into base.
    """
    result = deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result
