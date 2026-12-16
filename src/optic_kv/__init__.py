"""OPTIC-KV — Mechanistic layer-selective VLM image-KV eviction."""
from __future__ import annotations

from optic_kv.cache import OpticKVCache
from optic_kv.hooks import (
    OpticKVContext,
    build_causal_mask,
    build_image_knockout_mask,
    extract_image_mask,
    find_vlm_layers,
)
from optic_kv.policy import (
    OpticKVPolicy,
    OpticKVSavings,
    estimate_savings,
    parse_layer_spec,
)
from optic_kv.probe import (
    CalibrationResult,
    calibrate_optic_kv_policy,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "OpticKVPolicy",
    "OpticKVSavings",
    "parse_layer_spec",
    "estimate_savings",
    "OpticKVCache",
    "OpticKVContext",
    "build_causal_mask",
    "build_image_knockout_mask",
    "find_vlm_layers",
    "extract_image_mask",
    "CalibrationResult",
    "calibrate_optic_kv_policy",
]
