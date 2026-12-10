#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Weight Optimizer Runner

CLI entry point for running weight optimization phases.

Usage:
    # Run Phase A optimization with 200 trials
    python -m optimizer.runner --phase a --n-trials 200
    
    # Run Phase B (uses Phase A best params as base)
    python -m optimizer.runner --phase b --n-trials 200
    
    # Dry run (5 trials, no config writes)
    python -m optimizer.runner --phase a --n-trials 5 --dry-run
    
    # Show data summary
    python -m optimizer.runner --info
    
    # Restore configs from latest backups
    python -m optimizer.runner --restore
"""

import sys
import time
import shutil
import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any, List

# Add project root to path
_PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from optimizer.scoring_engine import ScoringEngine
from optimizer.data_loader import HistoricalDataLoader
from optimizer.forward_returns import ForwardReturnCalculator, ForwardReturnConfig
from optimizer.cpcv import CPCVSplitter, CPCVConfig
from optimizer.search_space import SearchSpaceBuilder
from optimizer.metrics import MetricCalculator, MetricConfig
from optimizer.objective import ObjectiveFunction, ObjectiveConfig
from optimizer.config_writer import ConfigWriter


def print_header(text: str):
    """Print formatted header."""
    print(f"\n{'='*70}")
    print(f"  {text}")
    print(f"{'='*70}")


def print_section(text: str):
    """Print section header."""
    print(f"\n{'─'*50}")
    print(f"  {text}")
    print(f"{'─'*50}")


def show_info():
    """Show data summary and study overview."""
    print_header("📊 Weight Optimizer — Data Summary")
    
    loader = HistoricalDataLoader()
    summary = loader.get_data_summary()
    
    for table_name, stats in summary.items():
        print(f"\n  {table_name}:")
        for key, val in stats.items():
            print(f"    {key}: {val}")
    
    # Show available study configs
    print_section("Search Space Overview")
    for phase in _PHASE_SEQUENCE:
        try:
            sb = SearchSpaceBuilder(phase=phase)
            n = sb.get_n_params()
            print(f"  {phase}: {n} parameters")
        except Exception:
            print(f"  {phase}: N/A")
    
    # Show phase dependency chain
    print_section("Phase Dependency Chain")
    print("  Phase 1: Score function internals — sub-weights + scaling params (standalone)")
    print("  Phase 2: Weight allocation + Regime detection (requires Phase 1)")
    print("  Phase 3: Penalty/Reward thresholds (requires Phase 1 + 2)")
    print("  Phase 4: Core Signal — temperature, logit weights, thresholds (requires Phase 1 + 2 + 3)")
    print("  Phase 5: Signal Refinement — outlier, hysteresis, adaptive temp (requires Phase 1-4)")
    print("  Phase 6: Context Rules — D7-D10, signal-age fatigue, logit guard (requires Phase 1-5)")
    print("  Phase 7: PR↔Signal coupling — pr_delta distribution + hysteresis (requires Phase 1-6)")
    print("  Phase 8: Structural Context — positional, R/R gate, fibonacci (requires Phase 1-7)")


# Phase metadata: keep dependency order and optional/best-effort status
# in one place so new phases do not require control-flow edits elsewhere.
_PHASE_METADATA = {
    'phase_1': {
        'dependencies': [],
        'best_effort': False,
    },
    'phase_2': {
        'dependencies': ['phase_1'],
        'best_effort': False,
    },
    'phase_3': {
        'dependencies': ['phase_1', 'phase_2'],
        'best_effort': False,
    },
    'phase_4': {
        'dependencies': ['phase_1', 'phase_2', 'phase_3'],
        'best_effort': False,
    },
    'phase_5': {
        'dependencies': ['phase_1', 'phase_2', 'phase_3', 'phase_4'],
        'best_effort': True,
    },
    'phase_6': {
        'dependencies': ['phase_1', 'phase_2', 'phase_3', 'phase_4', 'phase_5'],
        'best_effort': False,
    },
    'phase_7': {
        'dependencies': ['phase_1', 'phase_2', 'phase_3', 'phase_4', 'phase_5', 'phase_6'],
        'best_effort': False,
    },
    'phase_8': {
        'dependencies': ['phase_1', 'phase_2', 'phase_3', 'phase_4', 'phase_5', 'phase_6', 'phase_7'],
        'best_effort': False,
    },
}

_PHASE_SEQUENCE = list(_PHASE_METADATA.keys())
_PHASE_DEPENDENCIES = {
    phase: meta['dependencies']
    for phase, meta in _PHASE_METADATA.items()
}


def _load_prior_best_params(
    phase_key: str,
    storage: str,
    study_name_prefix: str = 'screener_weight_optimizer',
) -> Dict[str, Any]:
    """
    Load best parameters from prerequisite phase studies.
    
    Args:
        phase_key: Current phase (e.g., 'phase_b')
        storage: Optuna storage URL
        study_name_prefix: Common study name prefix
        
    Returns:
        Dict of flat param_name → value from all prerequisite phases.
        Empty dict for Phase A (no prerequisites).
        
    Raises:
        RuntimeError: If a prerequisite phase has not been completed.
    """
    import optuna
    
    dependencies = _PHASE_DEPENDENCIES.get(phase_key, [])
    
    prior_params = {}
    
    for prior_phase in dependencies:
        study_name = f"{study_name_prefix}_{prior_phase}"
        try:
            study = optuna.load_study(
                study_name=study_name,
                storage=storage,
            )
        except KeyError as exc:
            if _PHASE_METADATA.get(prior_phase, {}).get('best_effort', False):
                print(f"  ⚠ {prior_phase}: optional study not found (skipped)")
                continue
            raise RuntimeError(
                f"Phase '{prior_phase}' must be completed before {phase_key}. "
                f"Run: python -m optimizer.runner --phase {prior_phase}"
            ) from exc

        if study.best_trial:
            adopted = study.user_attrs.get('adopted', None)
            if adopted is False:
                print(f"  ℹ {prior_phase} best trial was NOT adopted (did not beat baseline). "
                      f"Skipping params & using production config as baseline.")
                continue
            
            prior_params.update(study.best_trial.params)
            print(f"  ✅ Loaded {prior_phase} best params "
                  f"(trial #{study.best_trial.number}, "
                  f"value={study.best_trial.value:.4f})")
        else:
            raise RuntimeError(
                f"Phase '{prior_phase}' study exists but has no "
                f"successful trials. Run Phase {prior_phase} first."
            )
    
    return prior_params


def restore_latest():
    """
    Restore all config files from their latest backups.
    """
    print_header("↩ Restoring configs from latest backups")
    
    writer = ConfigWriter()
    backup_dir = writer.config_dir / 'backups'
    
    if not backup_dir.exists():
        print("  ❌ No backup directory found")
        return
    
    restored = 0
    for config_name, config_path in writer.config_paths.items():
        pattern = f"{config_path.stem}_*{config_path.suffix}"
        backups = sorted(backup_dir.glob(pattern), reverse=True)
        if backups:
            latest = backups[0]
            shutil.copy2(latest, config_path)
            print(f"  ↩ Restored {config_name} from {latest.name}")
            restored += 1
        else:
            print(f"  — No backups found for {config_name}")
    
    if restored:
        print(f"\n  ✅ Restored {restored} config file(s)")
    else:
        print(f"\n  ❌ No backups to restore")


def run_optimization(
    phase: str = 'phase_a',
    n_trials: int = 200,
    dry_run: bool = False,
    timeout_hours: Optional[float] = None,
    force: bool = False,
):
    """
    Run weight optimization for a specific phase.
    
    Args:
        phase: Phase name ('phase_a', 'phase_b', 'phase_c', 'phase_d')
        n_trials: Number of Optuna trials
        dry_run: If True, run minimal trials and don't write configs
        timeout_hours: Max wall-clock time
        force: If True, skip baseline IC safety halt
    """
    import optuna
    
    phase_key = f'phase_{phase}' if not phase.startswith('phase_') else phase
    
    print_header(f"🚀 Weight Optimizer — {phase_key.upper()}")
    
    # =====================================================================
    # Step 1: Load configuration
    # =====================================================================
    print_section("Loading configuration")
    
    builder = SearchSpaceBuilder(phase=phase_key)
    study_cfg = builder.get_study_config()
    cpcv_cfg = builder.get_cpcv_config()
    metric_cfg = builder.get_metric_config()
    fwd_cfg = builder.get_forward_return_config()
    
    n_params = builder.get_n_params()
    print(f"  Phase: {phase_key}")
    print(f"  Parameters: {n_params}")
    print(f"  Trials: {n_trials}")
    print(f"  Timeout: {timeout_hours or study_cfg.get('timeout_hours', 4.0)}h")
    
    # =====================================================================
    # Step 2: Load historical data
    # =====================================================================
    print_section("Loading historical data")
    
    loader = HistoricalDataLoader()
    data_cfg = builder.optimizer_config.get('data', {})
    min_days = data_cfg.get('min_history_days', 60)
    
    universe = loader.get_universe(
        min_days=min_days,
        sector_filter=data_cfg.get('universe_filter', 'all')
    )
    print(f"  Universe: {len(universe)} stocks (min {min_days} days history)")
    
    if not universe:
        print("  ❌ No stocks with sufficient history. Run the screener first.")
        return
    
    # Load snapshots
    date_range = loader.get_date_range()
    print(f"  Date range: {date_range[0]} to {date_range[1]}")
    
    # Respect lookback_days from config
    lookback_days = data_cfg.get('date_range', {}).get('lookback_days')
    if lookback_days:
        from datetime import datetime, timedelta
        start_date = (datetime.now() - timedelta(days=lookback_days)).strftime('%Y-%m-%d')
        print(f"  Lookback: {lookback_days} days (from {start_date})")
    else:
        start_date = None
    snapshots = loader.load_snapshots(universe, start_date=start_date)
    n_snap = len(snapshots)
    print(f"  Loaded {n_snap} indicator snapshots")
    
    if n_snap < 100:
        print("  ❌ Not enough snapshots for optimization. Need at least 100.")
        return
    
    # =====================================================================
    # Step 3: Calculate forward returns
    # =====================================================================
    print_section("Calculating forward returns")
    
    fwd_calc = ForwardReturnCalculator(ForwardReturnConfig(
        horizons=fwd_cfg.get('horizons', [5, 10, 20]),
        primary_horizon=fwd_cfg.get('primary_horizon', 10),
    ))
    
    # Build price DataFrames from snapshots
    price_cache = _build_price_cache(snapshots)
    forward_returns = fwd_calc.calculate_from_prices(price_cache)
    print(f"  Forward returns: {len(forward_returns)} records")
    
    if forward_returns.empty:
        print("  ❌ Could not calculate forward returns. Check price data.")
        return
    
    # =====================================================================
    # Step 4: Load prior phase results (warm-start for B/C/D)
    # =====================================================================
    prior_params = {}
    prior_config = {}
    
    if phase_key != 'phase_1':
        print_section("Loading prior phase results")
        
        try:
            prior_params = _load_prior_best_params(
                phase_key=phase_key,
                storage=study_cfg.get('storage', ''),
                study_name_prefix=study_cfg.get('name', 'screener_weight_optimizer'),
            )
        except Exception as e:
            if dry_run:
                print(f"  ℹ Prior phase DB not available ({e}), using production baseline")
                prior_params = {}
            else:
                raise
        
        if prior_params:
            # Inject derived weights (Optuna best.params lacks them)
            # and convert flat prior params → nested config overrides.
            # Reuse current phase builder: to_config() is phase-agnostic
            # (pure string-split) and constraints cover all groups.
            prior_with_derived = builder.get_all_params_with_derived(prior_params)
            prior_config = builder.to_config(prior_with_derived)
            print(f"  Prior config layers: {list(prior_config.keys())}")
    
    # =====================================================================
    # Step 5: Compute baseline
    # =====================================================================
    baseline_label = "prior phase config" if prior_config else "production config"
    print_section(f"Computing baseline metrics ({baseline_label})")
    
    obj_config = ObjectiveConfig(
        phase=phase_key,
        primary_horizon=fwd_cfg.get('primary_horizon', 10),
    )
    
    cpcv_config = CPCVConfig(
        n_groups=cpcv_cfg.get('n_groups', 6),
        n_test_groups=cpcv_cfg.get('n_test_groups', 2),
        purge_days=cpcv_cfg.get('purge_days', 5),
        embargo_days=cpcv_cfg.get('embargo_days', 3),
        min_train_days=cpcv_cfg.get('min_train_days', 30),
    )
    
    raw_weights = metric_cfg.get('weights')
    metric_config = MetricConfig(
        metric_weights=raw_weights if raw_weights else MetricConfig().metric_weights,
        top_quintile_pct=metric_cfg.get('top_quintile_pct', 0.20),
        return_col=f"forward_return_{obj_config.primary_horizon}d",
        drawdown_col=f"max_drawdown_{obj_config.primary_horizon}d",
        hit_col=f"hit_{obj_config.primary_horizon}d",
    )
    
    objective = ObjectiveFunction(
        snapshots=snapshots,
        forward_returns=forward_returns,
        phase=phase_key,
        cpcv_config=cpcv_config,
        metric_config=metric_config,
        config=obj_config,
        prior_config=prior_config if prior_config else None,
        prior_params=prior_params if prior_params else None,
    )
    
    baseline = objective.get_baseline_metrics()
    print(f"  Baseline composite: {baseline.get('composite', 0):.4f}")
    for name, val in baseline.items():
        if name != 'composite':
            print(f"    {name}: {val:.4f}")
    
    # IC / Long-Short diagnostic — surface cross-phase issues early
    baseline_ic = baseline.get('information_coefficient', 0.0)
    baseline_ls = baseline.get('long_short_spread', 0.0)
    if baseline_ic < 0:
        print(f"\n  ⚠ CAUTION: Baseline IC = {baseline_ic:.4f} (NEGATIVE)")
        print(f"    Score ranking is ANTI-PREDICTIVE — higher scores → worse returns.")
        if prior_config:
            print(f"    Prior phase config may have interaction effects.")
        print(f"    Optimizer must recover IC ≥ 0 for usable results.")
        
        # Safety halt: prevent wasting compute on severely anti-predictive baseline
        if baseline_ic < -0.05 and not force:
            print(f"\n  ⛔ HALTED: Baseline IC = {baseline_ic:.4f} is below -0.05.")
            print(f"    Running optimization with severely anti-predictive baseline")
            print(f"    will waste compute. Fix upstream phases first.")
            print(f"    Use --force to override this safety check.")
            return
    
    if baseline_ls < 0:
        print(f"\n  ⚠ CAUTION: Baseline long-short spread = {baseline_ls:.4f} (NEGATIVE)")
        print(f"    Top-scored stocks underperform bottom-scored stocks.")
    
    # =====================================================================
    # Step 6: Run Optuna optimization
    # =====================================================================
    print_section(f"Running optimization ({n_trials} trials)")
    
    study_name = f"{study_cfg.get('name', 'screener_opt')}_{phase_key}"
    storage = study_cfg.get('storage', None)
    
    # Use in-memory storage for dry runs
    if dry_run:
        storage = None
    
    # Use phase-specific startup trials if configured
    default_startup = study_cfg.get('n_startup_trials', 30)
    phase_startup_overrides = study_cfg.get('phase_startup_overrides', {})
    n_startup = phase_startup_overrides.get(phase_key, default_startup)
    
    sampler = optuna.samplers.TPESampler(
        n_startup_trials=min(n_startup, n_trials),
        seed=study_cfg.get('sampler', {}).get('seed', 42),
    )
    
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=5,
        n_warmup_steps=2,
    )
    
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction=study_cfg.get('direction', 'maximize'),
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )
    
    # Set timeout
    actual_timeout = timeout_hours or study_cfg.get('timeout_hours', 4.0)
    timeout_seconds = actual_timeout * 3600
    
    start_time = time.time()
    
    try:
        study.optimize(
            objective,
            n_trials=n_trials,
            timeout=timeout_seconds,
            show_progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n  ⚠ Optimization interrupted by user")
    
    elapsed = time.time() - start_time
    
    # =====================================================================
    # Step 7: Report results
    # =====================================================================
    print_header("📈 Optimization Results")
    
    n_complete = len(study.trials)
    n_pruned = len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])
    
    print(f"  Trials completed: {n_complete} ({n_pruned} pruned)")
    print(f"  Wall time: {elapsed/60:.1f} minutes")
    
    # Safely access best_trial — Optuna raises ValueError if no trials completed
    try:
        best = study.best_trial
    except ValueError:
        best = None
    
    if best:
        print(f"\n  🏆 Best trial #{best.number}")
        print(f"     Composite metric: {best.value:.4f}")
        print(f"     Improvement vs baseline: {best.value - baseline.get('composite', 0):+.4f}")
        
        print_section("Best parameters")
        for name, val in sorted(best.params.items()):
            val_str = f"{val:.4f}" if isinstance(val, float) else str(val)
            print(f"    {name}: {val_str}")
        
        # =====================================================================
        # Step 8: Apply best params (if not dry run)
        # =====================================================================
        if not dry_run:
            baseline_composite = baseline.get('composite', 0)
            
            # Record outcome so downstream phases know if this study was adopted
            study.set_user_attr('adopted', bool(best.value > baseline_composite))
            study.set_user_attr('baseline_composite', baseline_composite)
            
            if best.value <= baseline_composite:
                print(f"\n  ⚠ Best trial composite ({best.value:.4f}) did NOT improve "
                      f"over baseline ({baseline_composite:.4f}). Skipping YAML save.")
                print(f"    Use existing config or adjust search space.")
            else:
                print_section("Applying best parameters to YAML configs")
                writer = ConfigWriter()
                
                # Recompute derived weights (Optuna best.params only has
                # suggest_*'d values, derived weights are missing)
                full_params = builder.get_all_params_with_derived(best.params)
                overrides = builder.to_config(full_params)
                backup_paths = writer.apply(full_params, config_overrides=overrides)
                
                print(f"\n  ✅ Done! Backups saved in config/backups/")
                print(f"  Use 'python -m optimizer.runner --restore' to revert if needed")
        else:
            print(f"\n  ℹ Dry run — no config files modified")
            
            # Show what would change
            writer = ConfigWriter()
            full_params = builder.get_all_params_with_derived(best.params)
            diffs = writer.preview(full_params)
            if diffs:
                print_section("Proposed changes (dry run)")
                for config_name, changes in diffs.items():
                    print(f"\n  {config_name}:")
                    for path, old_val, new_val in changes:
                        old_str = f"{old_val:.4f}" if isinstance(old_val, float) else str(old_val)
                        new_str = f"{new_val:.4f}" if isinstance(new_val, float) else str(new_val)
                        print(f"    {path}: {old_str} → {new_str}")
    else:
        print("  ❌ No successful trials!")


def run_all_phases(
    n_trials: int = 200,
    dry_run: bool = False,
    timeout_hours: Optional[float] = None,
    force: bool = False,
):
    """
    Run all optimization phases sequentially: 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8.
    
    Stops immediately if any phase fails (no successful trials).
    Prints a summary table at the end.
    
    Args:
        n_trials: Number of Optuna trials per phase
        dry_run: If True, run 5 trials per phase, no config writes
        timeout_hours: Max wall-clock time per phase
        force: If True, skip baseline IC safety halt
    """
    phases = _PHASE_SEQUENCE
    results = {}  # phase → {status, elapsed, best_value}
    total_start = time.time()
    
    print_header("🚀 Weight Optimizer — Full Pipeline (1 → 2 → 3 → 4 → 5 → 6 → 7 → 8)")
    print(f"  Trials per phase: {n_trials}")
    print(f"  Dry run: {dry_run}")
    print(f"  Timeout per phase: {timeout_hours or 'default'}h")
    
    for phase_key in phases:
        phase_start = time.time()
        phase_label = phase_key.replace('phase_', 'Phase ')
        
        print(f"\n{'▓'*70}")
        print(f"  {phase_label.upper()} / {len(phases)}")
        print(f"{'▓'*70}")
        
        try:
            run_optimization(
                phase=phase_key,
                n_trials=n_trials,
                dry_run=dry_run,
                timeout_hours=timeout_hours,
                force=force,
            )
            phase_elapsed = time.time() - phase_start
            results[phase_key] = {
                'status': '✅ Done',
                'elapsed': phase_elapsed,
            }
        except RuntimeError as e:
            phase_elapsed = time.time() - phase_start
            results[phase_key] = {
                'status': f'❌ Failed: {e}',
                'elapsed': phase_elapsed,
            }
            print(f"\n  ❌ {phase_label} failed: {e}")
            print(f"  ⛔ Aborting remaining phases.")
            break
        except KeyboardInterrupt:
            phase_elapsed = time.time() - phase_start
            results[phase_key] = {
                'status': '⚠ Interrupted',
                'elapsed': phase_elapsed,
            }
            print(f"\n  ⚠ Interrupted at {phase_label}")
            break
    
    # =====================================================================
    # Summary
    # =====================================================================
    total_elapsed = time.time() - total_start
    
    print_header("📋 Pipeline Summary")
    print(f"  Total wall time: {total_elapsed/60:.1f} minutes")
    print()
    
    for phase_key in phases:
        if phase_key in results:
            r = results[phase_key]
            phase_label = phase_key.replace('phase_', 'Phase ')
            elapsed_str = f"{r['elapsed']/60:.1f}min"
            print(f"  {phase_label}: {r['status']}  ({elapsed_str})")
        else:
            phase_label = phase_key.replace('phase_', 'Phase ')
            print(f"  {phase_label}: ⏭ Skipped")
    
    print()
    if all(r.get('status', '').startswith('✅') for r in results.values()) \
       and len(results) == len(phases):
        print("  🏆 All phases completed successfully!")
    elif dry_run:
        print("  ℹ Dry run complete — no config files modified.")


def _build_price_cache(snapshots: list) -> Dict[str, pd.DataFrame]:
    """
    Build minimal price DataFrames from indicator snapshots.
    
    For forward return calculation, we need Close and Open prices.
    
    The DB (screener_indicators_history) now stores Open/High/Low alongside Close.
    For older rows where OHLC is NULL, we fall back to Close (same as before).
    To populate real OHLC for historical data, re-run the backfill.
    
    Returns:
        Dict mapping symbol → DataFrame with columns:
        Close, Open, High, Low, has_real_ohlc (bool per row)
    """
    import logging
    from collections import defaultdict
    
    logger = logging.getLogger(__name__)
    
    by_symbol = defaultdict(list)
    for snap in snapshots:
        close = snap['close']
        raw_high = snap.get('high')
        raw_low = snap.get('low')
        raw_open = snap.get('open')
        
        # Track whether this row has real OHLC or is using Close fallback
        has_real_ohlc = (raw_high is not None and raw_low is not None
                         and raw_open is not None)
        
        by_symbol[snap['symbol']].append({
            'date': snap['date'],
            'Close': close,
            'Open': raw_open or close,
            'High': raw_high or close,
            'Low': raw_low or close,
            'has_real_ohlc': has_real_ohlc,
        })
    
    price_cache = {}
    n_approx = 0
    n_partial = 0
    
    for symbol, records in by_symbol.items():
        df = pd.DataFrame(records)
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date').sort_index()
        
        if len(df) >= 20:
            price_cache[symbol] = df
            
            real_pct = df['has_real_ohlc'].mean()
            if real_pct == 0:
                n_approx += 1
            elif real_pct < 1.0:
                n_partial += 1
    
    if n_approx > 0:
        logger.warning(
            "%d/%d symbols have NO real OHLC data (Open=High=Low=Close). "
            "max_drawdown for these symbols is a CLOSE-TO-CLOSE approximation "
            "that underestimates true intraday drawdown. "
            "Re-run backfill_screener to populate OHLC columns.",
            n_approx, len(price_cache),
        )
    if n_partial > 0:
        logger.info(
            "%d/%d symbols have partial OHLC (some days missing). "
            "Drawdown accuracy varies by date range.",
            n_partial, len(price_cache),
        )
    
    return price_cache


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Weight Optimizer — Optuna-based weight optimization for stock screener',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m optimizer.runner --info                    Show data summary
  python -m optimizer.runner --phase 1 --n-trials 200  Run Phase 1 (Score Internals)
  python -m optimizer.runner --phase 2 --n-trials 200  Run Phase 2 (needs Phase 1)
  python -m optimizer.runner --phase 3 --n-trials 200  Run Phase 3 (needs 1 + 2)
  python -m optimizer.runner --phase 4 --n-trials 200  Run Phase 4 (Core Signal, needs 1-3)
  python -m optimizer.runner --phase 5 --n-trials 200  Run Phase 5 (Signal Refinement, needs 1-4)
  python -m optimizer.runner --phase 6 --n-trials 200  Run Phase 6 (Context Rules, needs 1-5)
  python -m optimizer.runner --phase 7 --n-trials 200  Run Phase 7 (Cross-layer, needs 1-6)
  python -m optimizer.runner --phase 8 --n-trials 200  Run Phase 8 (Structural Context, needs 1-7)
  python -m optimizer.runner --phase all --n-trials 200  Run all phases 1→2→3→4→5→6→7→8
  python -m optimizer.runner --phase all --dry-run     Dry run all phases
  python -m optimizer.runner --restore                 Restore configs from backups
        """
    )
    
    parser.add_argument('--info', action='store_true', help='Show data summary')
    parser.add_argument('--phase', type=str, default='1', 
                       choices=['1', '2', '3', '4', '5', '6', '7', '8', 'all',
                                'phase_1', 'phase_2', 'phase_3', 'phase_4', 'phase_5', 'phase_6', 'phase_7', 'phase_8'],
                       help='Optimization phase (1/2/3/4/5/6/7/8/all)')
    parser.add_argument('--n-trials', type=int, default=200, help='Number of trials')
    parser.add_argument('--timeout', type=float, default=None, help='Timeout per phase in hours')
    parser.add_argument('--dry-run', action='store_true', help='Run 5 trials, no config writes')
    parser.add_argument('--force', action='store_true',
                       help='Skip baseline IC safety halt (run even if IC < -0.05)')
    parser.add_argument('--restore', action='store_true', help='Restore configs from latest backups')
    
    args = parser.parse_args()
    
    if args.info:
        show_info()
        return
    
    if args.restore:
        restore_latest()
        return
    
    n_trials = 5 if args.dry_run else args.n_trials
    
    # Run all phases sequentially
    if args.phase == 'all':
        run_all_phases(
            n_trials=n_trials,
            dry_run=args.dry_run,
            timeout_hours=args.timeout,
            force=args.force,
        )
        return
    
    run_optimization(
        phase=args.phase,
        n_trials=n_trials,
        dry_run=args.dry_run,
        timeout_hours=args.timeout,
        force=args.force,
    )


if __name__ == '__main__':
    main()
