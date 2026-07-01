"""Checkpoint loading and compatibility reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Tuple

import torch


COMMON_PREFIXES = ("module.", "_orig_mod.", "model.", "backbone.")


def extract_state_dict(checkpoint: Any) -> Mapping[str, torch.Tensor]:
    if isinstance(checkpoint, Mapping):
        for key in ("state_dict", "model", "model_state_dict"):
            value = checkpoint.get(key)
            if isinstance(value, Mapping):
                return value
    if isinstance(checkpoint, Mapping):
        return checkpoint
    raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)!r}")


def load_torch_checkpoint(path: str | Path, map_location: str = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _strip_prefix_once(key: str, prefix: str) -> str:
    return key[len(prefix) :] if key.startswith(prefix) else key


def map_legacy_key_to_new_key(key: str) -> str:
    new_key = key
    for prefix in ("module.", "_orig_mod."):
        new_key = _strip_prefix_once(new_key, prefix)
    if "mergeclassifier.soft_hgnn_" in new_key:
        new_key = new_key.replace("soft_hgnn_", "soft_hgnn_module.")
    return new_key


def _candidate_state_dicts(state_dict: Mapping[str, torch.Tensor]) -> Dict[str, Dict[str, torch.Tensor]]:
    candidates = {"identity": {map_legacy_key_to_new_key(k): v for k, v in state_dict.items()}}
    for prefix in COMMON_PREFIXES:
        candidates[f"strip:{prefix}"] = {
            map_legacy_key_to_new_key(_strip_prefix_once(k, prefix)): v for k, v in state_dict.items()
        }
    return candidates


def _score(candidate: Mapping[str, torch.Tensor], model_state: Mapping[str, torch.Tensor]) -> Tuple[int, int]:
    matched = 0
    shape_matched = 0
    for key, value in candidate.items():
        if key in model_state:
            matched += 1
            if tuple(model_state[key].shape) == tuple(value.shape):
                shape_matched += 1
    return shape_matched, matched


def align_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    model_state: Mapping[str, torch.Tensor],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    candidates = _candidate_state_dicts(state_dict)
    name, aligned = max(candidates.items(), key=lambda item: _score(item[1], model_state))

    loaded = {}
    shape_mismatch = []
    unexpected = []
    for key, value in aligned.items():
        if key not in model_state:
            unexpected.append(key)
        elif tuple(model_state[key].shape) != tuple(value.shape):
            shape_mismatch.append(
                {
                    "key": key,
                    "checkpoint_shape": list(value.shape),
                    "model_shape": list(model_state[key].shape),
                }
            )
        else:
            loaded[key] = value

    missing = [key for key in model_state.keys() if key not in loaded]
    loaded_ratio = len(loaded) / max(len(model_state), 1)
    report = {
        "mapping": name,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "shape_mismatch_keys": shape_mismatch,
        "loaded_keys": sorted(loaded.keys()),
        "loaded_ratio": loaded_ratio,
    }
    return loaded, report


def load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    strict: bool = True,
    map_location: str = "cpu",
) -> Dict[str, Any]:
    checkpoint = load_torch_checkpoint(checkpoint_path, map_location=map_location)
    state = extract_state_dict(checkpoint)
    model_state = model.state_dict()
    loaded, report = align_state_dict(state, model_state)

    if report["loaded_ratio"] < 0.95:
        raise RuntimeError(f"Loaded ratio below 0.95 for {checkpoint_path}: {report}")

    if strict and (
        report["missing_keys"] or report["unexpected_keys"] or report["shape_mismatch_keys"]
    ):
        raise RuntimeError(f"Strict checkpoint load failed before load_state_dict: {report}")

    if strict:
        model.load_state_dict(loaded, strict=True)
    else:
        merged: MutableMapping[str, torch.Tensor] = dict(model_state)
        merged.update(loaded)
        model.load_state_dict(merged, strict=True)
    return report
