#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for optimizer.runner phase dependency loading.

Verifies:
- Missing best-effort prior phases are skipped based on the missing prior,
  not the current phase being executed.
- Missing required prior phases still fail, including when running a
  best-effort current phase.
"""

from types import SimpleNamespace

import pytest
import optuna

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from optimizer import runner


def _make_study(params, value=0.42, number=7, adopted=True):
    """Create a minimal Optuna-like study object for runner tests."""
    return SimpleNamespace(
        best_trial=SimpleNamespace(
            params=params,
            number=number,
            value=value,
        ),
        user_attrs={'adopted': adopted},
    )


def test_load_prior_best_params_skips_missing_best_effort_prior(monkeypatch):
    """Phase 6 should continue if optional Phase 5 study is absent."""
    studies = {
        'test_optimizer_phase_1': _make_study({'p1': 1}),
        'test_optimizer_phase_2': _make_study({'p2': 2}),
        'test_optimizer_phase_3': _make_study({'p3': 3}),
        'test_optimizer_phase_4': _make_study({'p4': 4}),
    }

    def fake_load_study(*, study_name, storage):
        if study_name == 'test_optimizer_phase_5':
            raise KeyError('Record does not exist.')
        return studies[study_name]

    monkeypatch.setattr(optuna, 'load_study', fake_load_study)

    params = runner._load_prior_best_params(
        phase_key='phase_6',
        storage='sqlite:///dummy.db',
        study_name_prefix='test_optimizer',
    )

    assert params == {'p1': 1, 'p2': 2, 'p3': 3, 'p4': 4}


def test_load_prior_best_params_missing_required_prior_still_fails_for_phase_5(monkeypatch):
    """Running best-effort Phase 5 must not make its own prerequisites optional."""
    studies = {
        'test_optimizer_phase_1': _make_study({'p1': 1}),
        'test_optimizer_phase_3': _make_study({'p3': 3}),
        'test_optimizer_phase_4': _make_study({'p4': 4}),
    }

    def fake_load_study(*, study_name, storage):
        if study_name == 'test_optimizer_phase_2':
            raise KeyError('Record does not exist.')
        return studies[study_name]

    monkeypatch.setattr(optuna, 'load_study', fake_load_study)

    with pytest.raises(RuntimeError, match="Phase 'phase_2' must be completed before phase_5"):
        runner._load_prior_best_params(
            phase_key='phase_5',
            storage='sqlite:///dummy.db',
            study_name_prefix='test_optimizer',
        )
