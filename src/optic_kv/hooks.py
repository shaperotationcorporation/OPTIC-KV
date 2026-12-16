"""Attention-mask knockout helpers and non-mutating VLM hooks for OPTIC-KV.

Provides:
  - ``build_causal_mask`` and ``build_image_knockout_mask`` (exact exp230/231/234 causal knockout masks)
  - ``find_vlm_layers`` (architecture-portable decoder ModuleList locator for Qwen2.5-VL, Qwen3-VL,
    LLaVA, InternVL, and standard causal LMs)
  - ``extract_image_mask`` (detects visual placeholder token positions from ``input_ids``)
  - ``OpticKVContext`` (supports both ``mode="evict"`` with real physical VRAM compaction via
    ``OpticKVCache`` and ``mode="mask"`` for zero-cache causal ablation/calibration)
"""
from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn

from optic_kv.cache import OpticKVCache
from optic_kv.policy import OpticKVPolicy


def find_vlm_layers(model: nn.Module) -> tuple[nn.ModuleList, str]:
    """Locate the LLM decoder ``layers`` ModuleList across VLM and text-LM architectures."""
    candidates = (
        "model.language_model.layers",
        "language_model.model.layers",
        "language_model.layers",
        "model.layers",
        "transformer.h",
        "transformer.layers",
        "model.decoder.layers",
    )
    for path in candidates:
        cur: Any = model
        ok = True
        for attr in path.split("."):
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list)) and len(cur) > 0:
            return cur, path
    raise ValueError("Could not locate decoder layers ModuleList on model")


def extract_image_mask(
    input_ids: torch.Tensor,
    model_or_token_ids: nn.Module | tuple[int, ...] | list[int] | int,
) -> torch.Tensor:
    """Return boolean mask of visual token positions matching ``input_ids`` shape."""
    if isinstance(model_or_token_ids, nn.Module):
        cfg = getattr(model_or_token_ids, "config", None)
        ids: list[int] = []
        for attr in ("image_token_id", "image_token_index", "video_token_id", "vision_token_id"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and val >= 0:
                ids.append(val)
        if not ids:
            raise ValueError(
                "Model config has no image_token_id/image_token_index; pass explicit image_token_ids"
            )
    elif isinstance(model_or_token_ids, int):
        ids = [model_or_token_ids]
    else:
        ids = [int(x) for x in model_or_token_ids]

    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for tid in ids:
        mask |= (input_ids == tid)
    return mask


def build_causal_mask(seq_len: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Standard lower-triangular boolean causal mask ``[1, 1, L, L]``."""
    return torch.ones((seq_len, seq_len), dtype=torch.bool, device=device).tril()[None, None]


def build_image_knockout_mask(
    seq_len: int,
    image_mask: torch.Tensor,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Causal mask ``[1, 1, L, L]`` blocking text-after-image queries from attending to image keys.

    Matches the exact ``exp230``/``exp231``/``exp234`` causal knockout semantics:
      - Image tokens still attend causally to earlier tokens (including other image tokens).
      - Text tokens *before* the image attend normally.
      - Text tokens *after* any image token are masked out from reading image keys while keeping
        full causal attention to all text tokens.
    """
    dev = device if device is not None else image_mask.device
    img = torch.zeros(seq_len, dtype=torch.bool, device=dev)
    m1d = image_mask.reshape(-1).bool().to(dev)
    n_copy = min(seq_len, int(m1d.shape[0]))
    img[:n_copy] = m1d[:n_copy]

    causal = torch.ones((seq_len, seq_len), dtype=torch.bool, device=dev).tril()
    nz = torch.nonzero(img, as_tuple=False)
    if nz.numel() == 0:
        return causal[None, None]
    first_img = int(nz.min().item())
    # Queries at positions >= first_img that are NOT image tokens cannot read image keys
    q_text_after_img = (~img) & (torch.arange(seq_len, device=dev) >= first_img)
    blocked = q_text_after_img[:, None] & img[None, :]
    return (causal & (~blocked))[None, None]


class OpticKVContext:
    """Non-mutating context manager applying OPTIC-KV to any HuggingFace VLM or causal LM.

    Modes:
      - ``mode="evict"``: Pairs with an ``OpticKVCache`` so dropped layers physically free image KV
        after prefill and automatically slices any 4D attention mask columns on decode steps to match
        each dropped layer's compacted physical KV length.
      - ``mode="mask"``: Applies exact ``exp231/234`` causal knockout masks to ``policy.drop_layers``
        without requiring KV cache (ideal for ablation, verification, and calibration probes).
    """

    def __init__(
        self,
        model: nn.Module,
        policy: OpticKVPolicy,
        image_mask: torch.Tensor,
        *,
        mode: Literal["evict", "mask"] = "evict",
        cache: OpticKVCache | None = None,
    ) -> None:
        if mode not in ("evict", "mask"):
            raise ValueError(f"mode must be 'evict' or 'mask', got {mode!r}")
        self.model = model
        self.policy = policy
        self.mode = mode
        m = image_mask.detach().bool()
        if m.ndim == 2:
            m = m[0]
        self.image_mask = m
        self.layers, self.layers_path = find_vlm_layers(model)
        if len(self.layers) != policy.n_layers:
            raise ValueError(
                f"Policy n_layers={policy.n_layers} does not match model layers ({len(self.layers)})"
            )
        self.cache = cache if cache is not None else (
            OpticKVCache(policy=policy, image_mask=self.image_mask) if mode == "evict" else None
        )
        self._handles: list[Any] = []

    def _make_mask_hook(self, layer_idx: int):
        def _hook(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
            hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            seq_len = int(hs.shape[1])
            dev = hs.device
            if self.policy.should_evict_image_kv(layer_idx):
                mask = build_image_knockout_mask(seq_len, self.image_mask, device=dev)
            else:
                mask = build_causal_mask(seq_len, device=dev)
            # Match additive float mask convention if caller passed a float mask
            prev = kwargs.get("attention_mask", None)
            if prev is not None and prev.is_floating_point():
                neg_inf = torch.finfo(prev.dtype).min
                mask = torch.where(
                    mask,
                    torch.zeros((), device=dev, dtype=prev.dtype),
                    torch.tensor(neg_inf, device=dev, dtype=prev.dtype),
                )
            kwargs["attention_mask"] = mask
            return args, kwargs

        return _hook

    def _make_evict_mask_align_hook(self, layer_idx: int):
        """Align HF 4D attention mask columns on decode steps after image tokens were physically evicted."""
        def _hook(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
            if self.cache is None or layer_idx not in self.cache._evicted_layers:
                return args, kwargs
            attn_mask = kwargs.get("attention_mask", None)
            if attn_mask is None or attn_mask.ndim != 4:
                return args, kwargs
            hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            q_len = int(hs.shape[1])
            phys_past = self.cache.get_physical_seq_length(layer_idx)
            expected_kv = phys_past + q_len
            cur_kv = int(attn_mask.shape[-1])
            if cur_kv == expected_kv:
                return args, kwargs
            # Drop the evicted image-token column indices from the logical 4D mask
            keep = torch.ones(cur_kv, dtype=torch.bool, device=attn_mask.device)
            n_img_mask = min(cur_kv, int(self.image_mask.shape[0]))
            keep[:n_img_mask] = ~self.image_mask[:n_img_mask].to(device=attn_mask.device)
            keep_idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
            if int(keep_idx.shape[0]) == expected_kv:
                kwargs["attention_mask"] = attn_mask.index_select(-1, keep_idx)
            return args, kwargs

        return _hook

    def __enter__(self) -> "OpticKVContext":
        for i, layer in enumerate(self.layers):
            attn = getattr(layer, "self_attn", getattr(layer, "attn", None))
            if attn is None:
                continue
            if self.mode == "mask":
                h = attn.register_forward_pre_hook(self._make_mask_hook(i), with_kwargs=True)
            else:
                if not self.policy.should_evict_image_kv(i):
                    continue
                h = attn.register_forward_pre_hook(self._make_evict_mask_align_hook(i), with_kwargs=True)
            self._handles.append(h)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
