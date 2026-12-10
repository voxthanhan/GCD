#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Search Space Builder

Parses optimizer_config.yaml search space definitions into Optuna 
suggest_* calls. Handles:
- float ranges with optional step and log scale
- int ranges
- categorical choices
- Sum-to-one constraints (derived param = 1 - sum of others)
"""

import yaml
import optuna
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from copy import deepcopy


_OPTIMIZER_CONFIG_PATH = Path(__file__).parent.parent / 'config' / 'optimizer_config.yaml'


@dataclass
class SumToOneConstraint:
    """A group of params that must sum to 1.0."""
    group: str                    # e.g. "screener.default_weights"
    params: List[str]             # Sampled params
    derived: str                  # Param computed as 1 - sum(params)


class SearchSpaceBuilder:
    """
    Parse optimizer_config.yaml and sample Optuna trial params.
    
    Usage:
        builder = SearchSpaceBuilder(phase='phase_a')
        params = builder.sample(trial)               # Dict of param_name → value
        config_overrides = builder.to_config(params)  # Nested config dict
    """
    
    def __init__(self, phase: str = 'phase_a', config_path: Optional[Path] = None):
        """
        Args:
            phase: Which phase search space to use ('phase_a', 'phase_b', etc.)
            config_path: Path to optimizer_config.yaml
        """
        self.phase = phase
        self.config_path = config_path or _OPTIMIZER_CONFIG_PATH
        self.optimizer_config = self._load_config()
        
        # Parse search space for this phase
        self.param_defs = self.optimizer_config.get('search_space', {}).get(phase, {})
        
        # Parse constraints
        self.constraints = self._parse_constraints()
        
        # Validate step ranges at startup (fail-fast instead of runtime warnings)
        self._validate_step_ranges()
        
        # Validate constraint groups are feasible given search space bounds
        self._validate_constraints()
    
    def _load_config(self) -> dict:
        """Load optimizer config YAML."""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f) or {}
                import logging
                logging.getLogger(__name__).info(f"Loaded YAML config from: {self.config_path}")
                return data
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Optimizer config not found at {self.config_path}. "
                f"Create it from the template."
            )
    
    def _parse_constraints(self) -> List[SumToOneConstraint]:
        """Parse sum-to-one constraints from config."""
        constraints = []
        raw = self.optimizer_config.get('constraints', {}).get('sum_to_one', [])
        
        for c in raw:
            constraints.append(SumToOneConstraint(
                group=c['group'],
                params=c['params'],
                derived=c['derived'],
            ))
        
        return constraints
    
    def _validate_step_ranges(self):
        """
        Validate that (high - low) is divisible by step for all params.
        
        Raises ValueError at init time instead of letting Optuna emit
        silent runtime warnings that silently shrink the search space.
        """
        errors = []
        for name, defn in self.param_defs.items():
            step = defn.get('step')
            if step is None:
                continue
            low, high = defn['low'], defn['high']
            n_steps = round((high - low) / step)
            # Check if reconstructed high matches original high
            if abs((low + n_steps * step) - high) > 1e-9:
                errors.append(
                    f"  {name}: [{low}, {high}] step={step} "
                    f"→ range {high - low} not divisible by step"
                )
        if errors:
            raise ValueError(
                f"Step-range divisibility errors in {self.config_path.name} "
                f"(phase={self.phase}):\n" + "\n".join(errors)
            )
    
    def _validate_constraints(self):
        """
        Validate that search space bounds are compatible with sum-to-one constraints.
        
        For each constraint group where ALL sampled params exist in this phase,
        checks that:
        - max_sum = sum(highs) <= 0.95  (so derived >= 0.05)
        - min_sum = sum(lows)  >= 0.05  (so derived <= 0.95)
        
        Raises ValueError at init time if bounds allow infeasible regions.
        """
        errors = []
        for constraint in self.constraints:
            group_prefix = constraint.group + '.'
            highs = []
            lows = []
            
            for p_name in constraint.params:
                full_name = group_prefix + p_name
                if full_name in self.param_defs:
                    highs.append(self.param_defs[full_name]['high'])
                    lows.append(self.param_defs[full_name]['low'])
            
            # Only validate if ALL params of the group are in this phase
            if len(highs) != len(constraint.params):
                continue
            
            max_sum = sum(highs)
            min_sum = sum(lows)
            
            if max_sum > 0.95 + 1e-9:
                errors.append(
                    f"  {constraint.group}: sum(highs) = {max_sum:.4f} > 0.95 "
                    f"→ derived '{constraint.derived}' can be < 0.05"
                )
            if min_sum < 0.05 - 1e-9:
                errors.append(
                    f"  {constraint.group}: sum(lows) = {min_sum:.4f} < 0.05 "
                    f"→ derived '{constraint.derived}' can be > 0.95"
                )
        
        if errors:
            raise ValueError(
                f"Infeasible search space bounds in {self.config_path.name} "
                f"(phase={self.phase}) — derived params can violate [0.05, 0.95]:\n"
                + "\n".join(errors)
            )
    
    def sample(
        self, 
        trial: optuna.Trial, 
        prior_params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Sample all parameters in this phase's search space.
        
        Handles sum-to-one constraints by:
        1. Sampling N-1 params normally
        2. Computing derived param = 1.0 - sum(sampled)
        3. Pruning trial if derived param < 0 (infeasible)
        
        For cross-layer phases (e.g. Phase D) that tune only a subset 
        of a constraint group, prior_params provides the fixed values
        for the un-tuned params so constraints can still be computed.
        
        Args:
            trial: Optuna Trial object
            prior_params: Fixed params from prior phases (for partial 
                          constraint groups in cross-layer tuning)
            
        Returns:
            Dict of flat param_name → value
        """
        params = {}
        
        for param_name, param_def in self.param_defs.items():
            value = self._suggest_param(trial, param_name, param_def)
            params[param_name] = value
        
        # For cross-layer phases: inject prior params needed for
        # constraint groups where only a subset is being tuned
        if prior_params:
            for constraint in self.constraints:
                group_prefix = constraint.group + '.'
                for p_name in constraint.params:
                    full_name = group_prefix + p_name
                    if full_name not in params and full_name in prior_params:
                        params[full_name] = prior_params[full_name]
        
        # Apply sum-to-one constraints (compute derived params)
        params = self._apply_constraints(trial, params)
        
        return params
    
    def _suggest_param(
        self, 
        trial: optuna.Trial, 
        name: str, 
        definition: Dict[str, Any]
    ) -> Any:
        """Call the appropriate Optuna suggest_* method."""
        param_type = definition.get('type', 'float')
        
        if param_type == 'float':
            kwargs = {
                'low': definition['low'],
                'high': definition['high'],
            }
            if 'step' in definition:
                kwargs['step'] = definition['step']
            if definition.get('log', False):
                kwargs['log'] = True
            return trial.suggest_float(name, **kwargs)
        
        elif param_type == 'int':
            kwargs = {
                'low': definition['low'],
                'high': definition['high'],
            }
            if 'step' in definition:
                kwargs['step'] = definition['step']
            return trial.suggest_int(name, **kwargs)
        
        elif param_type == 'categorical':
            return trial.suggest_categorical(name, definition['choices'])
        
        else:
            raise ValueError(f"Unknown param type: {param_type} for {name}")
    
    def _apply_constraints(
        self, 
        trial: optuna.Trial, 
        params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Apply sum-to-one constraints and ordering constraints.
        
        For each constraint group, compute derived = 1.0 - sum(sampled).
        Validates that ALL params in the constraint are present before
        computing derived value. Prunes if derived is outside [0.05, 0.95].
        
        Also enforces ordering constraints for signal thresholds:
        strong.p_min >= moderate.p_min >= weak.p_min
        """
        for constraint in self.constraints:
            # Find sampled params in this constraint group
            group_prefix = constraint.group + '.'
            sampled_values = []
            missing_params = []
            
            for p_name in constraint.params:
                full_name = group_prefix + p_name
                # Match exact key or key with additional prefix separated by '.'
                matching_key = None
                for key in params:
                    if key == full_name or key.endswith('.' + full_name):
                        matching_key = key
                        break
                
                if matching_key is not None:
                    sampled_values.append(params[matching_key])
                else:
                    missing_params.append(p_name)
            
            # Skip constraint if none of the params exist in this phase
            if not sampled_values:
                continue
            
            # CRITICAL: All params must be present for correct derived calculation
            if missing_params:
                raise ValueError(
                    f"Constraint '{constraint.group}': found {len(sampled_values)}/"
                    f"{len(constraint.params)} params. "
                    f"Missing: {missing_params}. "
                    f"Cannot compute derived '{constraint.derived}'."
                )
            
            derived_value = 1.0 - sum(sampled_values)
            
            # Check feasibility: derived must be within valid weight range
            # Use epsilon tolerance for floating-point boundary values
            eps = 1e-9
            if derived_value < 0.05 - eps or derived_value > 0.95 + eps:
                raise optuna.TrialPruned(
                    f"Infeasible: {constraint.group}.{constraint.derived} "
                    f"= {derived_value:.3f} (valid range: [0.05, 0.95])"
                )
            
            # Store derived param
            derived_key = group_prefix + constraint.derived
            params[derived_key] = round(derived_value, 4)
        
        # Ordering constraint: signal thresholds must satisfy strong >= moderate >= weak
        # Without this, optimizer can sample e.g. moderate=0.65 > strong=0.60,
        # which silently breaks signal classification (all STRONG become MODERATE).
        strong_key = 'signal_classifier.signal_thresholds.strong.p_min'
        moderate_key = 'signal_classifier.signal_thresholds.moderate.p_min'
        weak_key = 'signal_classifier.signal_thresholds.weak.p_min'
        
        if all(k in params for k in [strong_key, moderate_key, weak_key]):
            if params[moderate_key] > params[strong_key]:
                raise optuna.TrialPruned(
                    f"Infeasible: moderate.p_min ({params[moderate_key]:.2f}) > "
                    f"strong.p_min ({params[strong_key]:.2f})"
                )
            if params[weak_key] > params[moderate_key]:
                raise optuna.TrialPruned(
                    f"Infeasible: weak.p_min ({params[weak_key]:.2f}) > "
                    f"moderate.p_min ({params[moderate_key]:.2f})"
                )
            # Minimum separation between tiers: prevent threshold collapse
            # where tiers converge to near-identical p_min values, making
            # signal strength distinctions meaningless (e.g., MUA vs THEO DÕI
            # entirely determined by gap alone, not probability level).
            _MIN_TIER_GAP = 0.05  # 5pp minimum between adjacent tiers
            _MIN_STRONG_WEAK_GAP = 0.15  # 15pp minimum across full range
            if params[strong_key] - params[moderate_key] < _MIN_TIER_GAP:
                raise optuna.TrialPruned(
                    f"Threshold collapse: strong - moderate = "
                    f"{params[strong_key] - params[moderate_key]:.3f} < {_MIN_TIER_GAP}"
                )
            if params[moderate_key] - params[weak_key] < _MIN_TIER_GAP:
                raise optuna.TrialPruned(
                    f"Threshold collapse: moderate - weak = "
                    f"{params[moderate_key] - params[weak_key]:.3f} < {_MIN_TIER_GAP}"
                )
            if params[strong_key] - params[weak_key] < _MIN_STRONG_WEAK_GAP:
                raise optuna.TrialPruned(
                    f"Threshold collapse: strong - weak = "
                    f"{params[strong_key] - params[weak_key]:.3f} < {_MIN_STRONG_WEAK_GAP}"
                )
        
        return params
    
    def to_config(self, params: Dict[str, Any]) -> Dict[str, Dict]:
        """
        Convert flat params dict to nested config overrides.
        
        Input:  {"screener.default_weights.trend": 0.35, ...}
        Output: {"screener": {"default_weights": {"trend": 0.35}}, ...}
        
        Returns:
            Dict mapping config_name → nested params dict.
            Config names: 'screener', 'penalty_reward', 'signal_classifier'
            Note: 'score_functions' is NOT supported (module-level singleton).
        """
        configs = {}
        
        for param_name, value in params.items():
            parts = param_name.split('.')
            if len(parts) < 2:
                continue
            
            config_name = parts[0]  # e.g., 'screener', 'score_functions'
            
            if config_name not in configs:
                configs[config_name] = {}
            
            # Build nested dict for remaining path
            current = configs[config_name]
            for part in parts[1:-1]:
                # Convert numeric strings to int (e.g., stage_adjustments keys)
                try:
                    part_key = int(part)
                except ValueError:
                    part_key = part
                if part_key not in current:
                    current[part_key] = {}
                current = current[part_key]
            
            # Last key: also try int conversion
            last_key = parts[-1]
            try:
                last_key = int(last_key)
            except ValueError:
                pass
            current[last_key] = value
        
        return configs
    
    def get_all_params_with_derived(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Recompute all sum-to-one derived params from flat param dict.
        
        Optuna's best_trial.params only contains suggest_*'d values;
        derived params (e.g. volatility = 1 - trend - momentum - volume)
        are missing. This method recomputes them so configs written to
        YAML have complete weight groups that sum to 1.0.
        
        Args:
            params: Flat param dict (may be missing derived values)
            
        Returns:
            New dict with all original params + derived params added.
        """
        full = dict(params)
        
        for constraint in self.constraints:
            group_prefix = constraint.group + '.'
            sampled_values = []
            
            for p_name in constraint.params:
                full_name = group_prefix + p_name
                matching_key = None
                for key in full:
                    if key == full_name or key.endswith('.' + full_name):
                        matching_key = key
                        break
                if matching_key is not None:
                    sampled_values.append(full[matching_key])
            
            # Only compute derived if ALL sampled params are present
            if len(sampled_values) == len(constraint.params):
                derived_key = group_prefix + constraint.derived
                full[derived_key] = round(1.0 - sum(sampled_values), 4)
        
        return full
    
    def get_param_names(self) -> List[str]:
        """Return list of all parameter names in this phase."""
        return list(self.param_defs.keys())
    
    def get_n_params(self) -> int:
        """Return number of parameters in this phase."""
        return len(self.param_defs)
    
    def get_study_config(self) -> Dict[str, Any]:
        """Return study-level configuration."""
        return self.optimizer_config.get('study', {})
    
    def get_cpcv_config(self) -> Dict[str, Any]:
        """Return CPCV configuration."""
        return self.optimizer_config.get('cpcv', {})
    
    def get_metric_config(self) -> Dict[str, Any]:
        """Return metric configuration."""
        return self.optimizer_config.get('metrics', {})
    
    def get_forward_return_config(self) -> Dict[str, Any]:
        """Return forward return configuration."""
        return self.optimizer_config.get('forward_returns', {})
