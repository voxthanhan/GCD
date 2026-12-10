#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Config Writer

Export best Optuna trial parameters back to production YAML config files.

Safety features:
- Backup original configs before overwriting
- Dry-run mode (print changes without writing)
- Diff output showing before/after values
"""

import yaml
import shutil
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple
from copy import deepcopy

from optimizer.utils import deep_merge as _deep_merge
from optimizer.scoring_engine import ScoringEngine


# Config file paths
_CONFIG_DIR = Path(__file__).parent.parent / 'config'

_CONFIG_PATHS = {
    'screener': _CONFIG_DIR / 'screener_config.yaml',
    'score_functions': _CONFIG_DIR / 'score_functions_config.yaml',
    'penalty_reward': _CONFIG_DIR / 'penalty_reward_config.yaml',
    'signal_classifier': _CONFIG_DIR / 'signal_classifier_config.yaml',
}


class ConfigWriter:
    """
    Write optimized parameters back to YAML config files.
    
    Usage:
        writer = ConfigWriter()
        
        # Preview changes
        diffs = writer.preview(best_params)
        for config_name, changes in diffs.items():
            for path, old_val, new_val in changes:
                print(f"  {path}: {old_val} → {new_val}")
        
        # Apply changes (with backup)
        writer.apply(best_params)
    """
    
    def __init__(self, config_dir: Optional[Path] = None):
        self.config_dir = config_dir or _CONFIG_DIR
        self.config_paths = {
            name: self.config_dir / path.name
            for name, path in _CONFIG_PATHS.items()
        }
    
    def preview(
        self, 
        params: Dict[str, Any],
        config_overrides: Optional[Dict[str, Dict]] = None
    ) -> Dict[str, List[Tuple[str, Any, Any]]]:
        """
        Preview parameter changes without writing.
        
        Args:
            params: Flat param dict from Optuna (e.g., {'screener.default_weights.trend': 0.35})
            config_overrides: Pre-computed nested overrides (alternative to flat params)
            
        Returns:
            Dict mapping config_name → list of (param_path, old_value, new_value)
        """
        config_overrides = self._resolve_overrides(params, config_overrides)
        
        diffs = {}
        
        for config_name, overrides in config_overrides.items():
            if config_name not in self.config_paths:
                continue
            
            config_path = self.config_paths[config_name]
            current = self._load_yaml(config_path)
            sanitized_current = self._sanitize_loaded_config(config_name, current)
            updated = _deep_merge(sanitized_current, overrides)
            self._validate_merged_config(config_name, updated)
            
            changes = []
            self._collect_full_diffs(current, updated, '', changes)
            
            if changes:
                diffs[config_name] = changes
        
        return diffs
    
    def apply(
        self,
        params: Dict[str, Any],
        config_overrides: Optional[Dict[str, Dict]] = None,
        backup: bool = True,
        dry_run: bool = False
    ) -> Dict[str, Path]:
        """
        Apply optimized parameters to YAML config files.
        
        Args:
            params: Flat param dict from Optuna
            config_overrides: Pre-computed nested overrides
            backup: Whether to backup original configs
            dry_run: If True, only print changes without writing
            
        Returns:
            Dict mapping config_name → backup file path (if backup=True)
        """
        config_overrides = self._resolve_overrides(params, config_overrides)
        
        backup_paths = {}
        
        for config_name, overrides in config_overrides.items():
            if config_name not in self.config_paths:
                continue
            
            config_path = self.config_paths[config_name]
            
            if not config_path.exists():
                print(f"⚠ Config file not found: {config_path}")
                continue
            
            # Load current config
            current = self._load_yaml(config_path)
            sanitized_current = self._sanitize_loaded_config(config_name, current)
            
            # Backup
            if backup and not dry_run:
                backup_path = self._backup(config_path)
                backup_paths[config_name] = backup_path
            
            # Apply overrides
            updated = _deep_merge(sanitized_current, overrides)
            self._validate_merged_config(config_name, updated)
            
            # Show diff
            changes = []
            self._collect_full_diffs(current, updated, '', changes)
            
            if changes:
                print(f"\n{'='*60}")
                print(f"📝 {config_name} ({config_path.name})")
                print(f"{'='*60}")
                for path, old_val, new_val in changes:
                    old_str = f"{old_val:.4f}" if isinstance(old_val, float) else str(old_val)
                    new_str = f"{new_val:.4f}" if isinstance(new_val, float) else str(new_val)
                    print(f"  {path}: {old_str} → {new_str}")
            
            # Write
            if not dry_run:
                self._write_yaml(config_path, updated)
                print(f"  ✅ Saved to {config_path}")
        
        return backup_paths

    def _resolve_overrides(
        self,
        params: Dict[str, Any],
        config_overrides: Optional[Dict[str, Dict]],
    ) -> Dict[str, Dict]:
        """Resolve and normalize overrides from flat params and/or nested config."""
        overrides: Dict[str, Dict] = {}

        if params:
            overrides = self._params_to_overrides(params)

        if config_overrides:
            normalized = self._normalize_config_overrides(config_overrides)
            overrides = _deep_merge(overrides, normalized)

        return overrides
    
    def restore_backups(self, backup_paths: Dict[str, Path]):
        """Restore original configs from backups."""
        for config_name, backup_path in backup_paths.items():
            if config_name in self.config_paths and backup_path.exists():
                config_path = self.config_paths[config_name]
                shutil.copy2(backup_path, config_path)
                print(f"  ↩ Restored {config_name} from {backup_path}")
    
    def _params_to_overrides(self, params: Dict[str, Any]) -> Dict[str, Dict]:
        """
        Convert flat param dict to nested config overrides.
        
        Input:  {'screener.default_weights.trend': 0.35, ...}
        Output: {'screener': {'default_weights': {'trend': 0.35}}, ...}
        
        Special case: signal_classifier.weights.*_bull params are expanded
        to [bull, neutral, -bull] triplets matching the YAML list format.
        """
        # Pre-process: expand *_bull shorthand → full triplets
        expanded_params = self._expand_bull_weights(params)
        
        overrides = {}
        
        for param_name, value in expanded_params.items():
            parts = param_name.split('.')
            if len(parts) < 2:
                continue
            
            config_name = parts[0]
            
            if config_name not in overrides:
                overrides[config_name] = {}
            
            current = overrides[config_name]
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
        
        return overrides

    def _normalize_config_overrides(
        self,
        config_overrides: Dict[str, Dict],
    ) -> Dict[str, Dict]:
        """Normalize nested overrides to the canonical on-disk config shape."""
        normalized = deepcopy(config_overrides)

        signal_cfg = normalized.get('signal_classifier')
        if isinstance(signal_cfg, dict):
            weights = signal_cfg.get('weights')
            if isinstance(weights, dict):
                signal_cfg['weights'] = self._normalize_signal_weight_mapping(weights)

        return normalized

    def _normalize_signal_weight_mapping(self, weights: Dict[str, Any]) -> Dict[str, Any]:
        """Convert legacy `*_bull` shorthand weights into canonical triplets."""
        shorthand_factors = {key[:-5] for key in weights if key.endswith('_bull')}
        triplet_factors = {key for key in weights if not key.endswith('_bull')}
        conflicts = sorted(shorthand_factors & triplet_factors)
        if conflicts:
            raise ValueError(
                "Ambiguous signal_classifier.weights override: both canonical and "
                f"legacy shorthand provided for {conflicts}"
            )

        normalized: Dict[str, Any] = {}
        for key, value in weights.items():
            if key.endswith('_bull'):
                factor = key[:-5]
                neutral = ScoringEngine._NEUTRAL_DEFAULTS.get(factor, 0.0)
                ratio = ScoringEngine._BEAR_RATIOS.get(factor, 1.0)
                normalized[factor] = [value, neutral, -value * ratio]
            else:
                normalized[key] = deepcopy(value)

        return normalized
    
    def _expand_bull_weights(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Expand signal_classifier.weights.*_bull shorthand into full triplets.
        
        Input:  {'signal_classifier.weights.trend_bull': 0.25, ...}
        Output: {'signal_classifier.weights.trend': [0.25, -0.02, -0.25 * ratio], ...}
        
        Convention: bearish = -bullish * bear_ratio, neutral from _NEUTRAL_DEFAULTS.
        Bear ratios from ScoringEngine._BEAR_RATIOS (single source of truth).
        Non-bull params are passed through unchanged.
        """
        result = {}
        for param_name, value in params.items():
            if (param_name.startswith('signal_classifier.weights.')
                    and param_name.endswith('_bull')):
                # Extract factor name: signal_classifier.weights.trend_bull → trend
                factor = param_name.split('.')[-1][:-5]  # Remove '_bull'
                neutral = ScoringEngine._NEUTRAL_DEFAULTS.get(factor, 0.0)
                ratio = ScoringEngine._BEAR_RATIOS.get(factor, 1.0)
                # Replace with triplet key (without _bull suffix)
                new_key = param_name[:-5]  # signal_classifier.weights.trend
                result[new_key] = [value, neutral, -value * ratio]
            else:
                result[param_name] = value
        return result

    def _sanitize_loaded_config(self, config_name: str, current: dict) -> dict:
        """Remove obsolete persisted fields before merging new overrides."""
        sanitized = deepcopy(current)

        if config_name == 'signal_classifier':
            weights = sanitized.get('weights')
            if isinstance(weights, dict):
                for key in list(weights.keys()):
                    if key.endswith('_bull'):
                        del weights[key]

        return sanitized

    def _validate_merged_config(self, config_name: str, updated: dict):
        """Validate critical config invariants before writing to disk."""
        if config_name != 'signal_classifier':
            return

        weights = updated.get('weights')
        if not isinstance(weights, dict):
            raise ValueError(
                "signal_classifier.weights must be a mapping after applying overrides."
            )

        legacy = sorted(key for key in weights if key.endswith('_bull'))
        if legacy:
            raise ValueError(
                "Refusing to write signal_classifier config with legacy `*_bull` keys: "
                f"{legacy}"
            )

        invalid_triplets = sorted(
            key for key, value in weights.items()
            if isinstance(value, list) and len(value) != 3
        )
        if invalid_triplets:
            raise ValueError(
                "signal_classifier.weights triplets must have length 3. "
                f"Invalid keys: {invalid_triplets}"
            )
    
    def _backup(self, config_path: Path) -> Path:
        """Create timestamped backup of config file."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_dir = self.config_dir / 'backups'
        backup_dir.mkdir(exist_ok=True)
        
        backup_path = backup_dir / f"{config_path.stem}_{timestamp}{config_path.suffix}"
        shutil.copy2(config_path, backup_path)
        print(f"  💾 Backup: {backup_path}")
        
        return backup_path
    
    def _load_yaml(self, path: Path) -> dict:
        """Load YAML file."""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f) or {}
                import logging
                logging.getLogger(__name__).info(f"Loaded YAML config from: {path}")
                return data
        except FileNotFoundError:
            return {}
    
    def _write_yaml(self, path: Path, data: dict):
        """Write dict to YAML file with nice formatting."""
        with open(path, 'w', encoding='utf-8') as f:
            yaml.dump(
                data, f, 
                default_flow_style=False,
                allow_unicode=True,
                sort_keys=False,
                width=120,
            )
    
    # _deep_merge replaced by shared optimizer.utils.deep_merge
    
    def _collect_full_diffs(
        self,
        current: dict,
        updated: dict,
        prefix: str,
        changes: List[Tuple[str, Any, Any]]
    ):
        """Recursively collect full diffs, including deletions from sanitized config."""
        ordered_keys = list(current.keys())
        ordered_keys.extend(key for key in updated.keys() if key not in current)

        for key in ordered_keys:
            path = f"{prefix}.{key}" if prefix else key

            old_present = key in current
            new_present = key in updated

            if not new_present:
                changes.append((path, current[key], '<removed>'))
                continue
            if not old_present:
                changes.append((path, '<missing>', updated[key]))
                continue

            old_val = current[key]
            new_val = updated[key]

            if isinstance(old_val, dict) and isinstance(new_val, dict):
                self._collect_full_diffs(old_val, new_val, path, changes)
            elif old_val != new_val:
                changes.append((path, old_val, new_val))
