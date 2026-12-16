"""Cross-architecture OPTIC-KV layer-knockout calibration probe (exp231 / exp234).

Automatically discovers a VLM family's:
  1. Safe early-eviction cutoff ``L_start`` (sweep ``before_L = {0..L-1}``)
  2. Peak visual-read layer (single-layer ``block_l`` knockout margin drop)
  3. Safe late-eviction cutoff ``L_end`` for short-VQA mode (sweep ``after_L = {L..nL-1}``)

Retention metric matches ``exp231`` exactly:
    retained(arm) = (margin(arm) - margin(ko_all)) / (margin(ref) - margin(ko_all))
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

import torch
import torch.nn as nn

from optic_kv.hooks import OpticKVContext, find_vlm_layers
from optic_kv.policy import OpticKVPolicy


@dataclass
class CalibrationResult:
    """Output of cross-architecture OPTIC-KV layer-knockout calibration."""

    n_layers: int
    ref_margin: float
    ko_all_margin: float
    before_retention: dict[int, float]
    after_retention: dict[int, float]
    single_layer_drop: dict[int, float]
    peak_read_layer: int
    safe_early_cutoff: int
    safe_late_cutoff: int
    caption_safe_policy: OpticKVPolicy
    vqa_spatial_policy: OpticKVPolicy

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_layers": self.n_layers,
            "ref_margin": round(self.ref_margin, 4),
            "ko_all_margin": round(self.ko_all_margin, 4),
            "before_retention": {str(k): round(v, 4) for k, v in self.before_retention.items()},
            "after_retention": {str(k): round(v, 4) for k, v in self.after_retention.items()},
            "single_layer_drop": {str(k): round(v, 4) for k, v in self.single_layer_drop.items()},
            "peak_read_layer": self.peak_read_layer,
            "safe_early_cutoff": self.safe_early_cutoff,
            "safe_late_cutoff": self.safe_late_cutoff,
            "caption_safe_policy": self.caption_safe_policy.to_dict(),
            "vqa_spatial_policy": self.vqa_spatial_policy.to_dict(),
        }


@torch.no_grad()
def calibrate_optic_kv_policy(
    model: nn.Module,
    items: list[dict[str, Any]],
    score_fn: Callable[[nn.Module, dict[str, Any]], float],
    *,
    step: int = 2,
    retention_threshold: float = 0.95,
    run_single_layer: bool = True,
    model_family: str = "calibrated",
) -> CalibrationResult:
    """Run the ``exp231``/``exp234`` causal knockout sweep to lock safe eviction boundaries.

    Each item in ``items`` must contain ``"image_mask"`` (1D bool tensor) plus any fields needed
    by ``score_fn(model, item) -> float`` (e.g. target-vs-distractor log-prob margin).
    """
    if not items:
        raise ValueError("items must be non-empty")
    layers, _ = find_vlm_layers(model)
    n_layers = len(layers)
    step = max(1, int(step))

    def _eval_blocked(blocked: tuple[int, ...]) -> float:
        pol = OpticKVPolicy(n_layers=n_layers, drop_layers=blocked, mode="custom", model_family=model_family)
        vals: list[float] = []
        for it in items:
            with OpticKVContext(model, pol, it["image_mask"], mode="mask"):
                vals.append(float(score_fn(model, it)))
        return float(sum(vals) / max(1, len(vals)))

    m_ref = _eval_blocked(())
    m_ko = _eval_blocked(tuple(range(n_layers)))
    denom = m_ref - m_ko
    if abs(denom) < 1e-8:
        denom = 1.0

    def _ret(m_arm: float) -> float:
        return float((m_arm - m_ko) / denom)

    before_ret: dict[int, float] = {}
    after_ret: dict[int, float] = {}
    cut_points = list(range(step, n_layers, step))
    for L in cut_points:
        before_ret[L] = _ret(_eval_blocked(tuple(range(L))))
        after_ret[L] = _ret(_eval_blocked(tuple(range(L, n_layers))))

    single_drop: dict[int, float] = {}
    if run_single_layer:
        for l in range(n_layers):
            r_l = _ret(_eval_blocked((l,)))
            single_drop[l] = float(1.0 - r_l)
        peak_layer = max(single_drop, key=lambda k: single_drop[k])
    else:
        peak_layer = n_layers // 2

    # Largest early prefix L where dropping 0..L-1 preserves >= retention_threshold
    safe_early = 0
    for L in sorted(before_ret):
        if before_ret[L] >= retention_threshold:
            safe_early = L
        else:
            break

    # Smallest late suffix L_end > safe_early where dropping L_end..n_layers-1 preserves >= retention_threshold
    safe_late = n_layers
    for L in sorted(after_ret, reverse=True):
        if L <= safe_early:
            break
        if after_ret[L] >= retention_threshold:
            safe_late = L
        else:
            break

    caption_pol = OpticKVPolicy(
        n_layers=n_layers,
        drop_layers=tuple(range(safe_early)),
        mode="caption_safe",
        model_family=model_family,
    )
    vqa_drop = tuple(range(safe_early)) + tuple(range(safe_late, n_layers))
    vqa_pol = OpticKVPolicy(
        n_layers=n_layers,
        drop_layers=vqa_drop,
        mode="vqa_spatial",
        model_family=model_family,
    )
    return CalibrationResult(
        n_layers=n_layers,
        ref_margin=m_ref,
        ko_all_margin=m_ko,
        before_retention=before_ret,
        after_retention=after_ret,
        single_layer_drop=single_drop,
        peak_read_layer=peak_layer,
        safe_early_cutoff=safe_early,
        safe_late_cutoff=safe_late,
        caption_safe_policy=caption_pol,
        vqa_spatial_policy=vqa_pol,
    )
