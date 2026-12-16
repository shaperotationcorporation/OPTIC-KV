"""Drop-in HuggingFace `DynamicCache` subclass implementing physical OPTIC-KV layer-selective eviction.

Compatible with both ``transformers`` 4.x (``key_cache`` / ``value_cache``) and ``transformers`` 5.x
(``layers[i].keys`` / ``layers[i].values``).

Key invariants:
  1. On dropped layers (e.g. L0–L9), image token KV entries are physically evicted immediately after
     prefill so VRAM is actually freed while ALL text token KV entries are preserved intact.
  2. On kept layers (e.g. L10–L35 in ``caption_safe`` or L10–L31 in ``vqa_spatial``), all image
     and text KV entries remain untouched.
  3. ``get_seq_length()`` always returns the TRUE logical sequence length so RoPE, ``cache_position``,
     and HuggingFace ``generate()`` stay 100% position-accurate; ``get_physical_seq_length(layer_idx)``
     returns the actual compacted KV tensor length for that layer.
  4. Compact cartridge persistence (``save_cartridge`` / ``load_cartridge``) writes only surviving
     KV tensors to ``.safetensors`` + JSON metadata, omitting evicted image blocks on disk.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from transformers.cache_utils import DynamicCache

from optic_kv.policy import OpticKVPolicy


class OpticKVCache(DynamicCache):
    """Physical layer-selective visual-KV eviction cache for Vision-Language Models."""

    def __init__(
        self,
        policy: OpticKVPolicy,
        image_mask: torch.Tensor | None = None,
        *,
        auto_evict_after_prefill: bool = True,
    ) -> None:
        super().__init__()
        self.policy = policy
        self.auto_evict_after_prefill = bool(auto_evict_after_prefill)
        self._image_mask: torch.Tensor | None = None
        if image_mask is not None:
            self.set_image_mask(image_mask)
        self._logical_seq_len: int = 0
        self._evicted_layers: set[int] = set()
        self._evicted_token_counts: dict[int, int] = {}
        self._evicted_bytes_total: int = 0
        self._prefill_len: int = 0

    def set_image_mask(self, image_mask: torch.Tensor) -> None:
        """Register boolean ``[S_prefill]`` (or ``[1, S_prefill]``) visual-token mask for prefill."""
        m = image_mask.detach().bool()
        if m.ndim == 2:
            if m.shape[0] != 1:
                raise ValueError(f"OpticKVCache currently expects batch_size=1 for per-token image mask, got {tuple(m.shape)}")
            m = m[0]
        if m.ndim != 1:
            raise ValueError(f"Expected 1D or [1, S] image_mask, got shape {tuple(m.shape)}")
        self._image_mask = m
        self._prefill_len = int(m.shape[0])

    @property
    def image_mask(self) -> torch.Tensor | None:
        return self._image_mask

    @property
    def evicted_layers(self) -> tuple[int, ...]:
        return tuple(sorted(self._evicted_layers))

    # --- Internal compatibility layer for transformers 4.x and 5.x ---

    def _num_stored_layers(self) -> int:
        if hasattr(self, "key_cache"):
            return len(self.key_cache)
        if hasattr(self, "layers"):
            return len(self.layers)
        return 0

    def _get_kv(self, layer_idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if hasattr(self, "key_cache"):
            if layer_idx >= len(self.key_cache):
                return None, None
            return self.key_cache[layer_idx], self.value_cache[layer_idx]
        if hasattr(self, "layers"):
            if layer_idx >= len(self.layers):
                return None, None
            lyr = self.layers[layer_idx]
            return getattr(lyr, "keys", None), getattr(lyr, "values", None)
        return None, None

    def _set_kv(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        if hasattr(self, "key_cache"):
            self.key_cache[layer_idx] = k
            self.value_cache[layer_idx] = v
            return
        if hasattr(self, "layers"):
            self.layers[layer_idx].keys = k
            self.layers[layer_idx].values = v
            return
        raise RuntimeError("Unsupported DynamicCache layout")

    # --- Public DynamicCache overrides ---

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        """Return logical sequence length so RoPE and HF generate() stay position-accurate."""
        if self._logical_seq_len > 0:
            return self._logical_seq_len
        return super().get_seq_length(0 if layer_idx is None else layer_idx)

    def get_physical_seq_length(self, layer_idx: int) -> int:
        """Return actual physical sequence length stored in KV tensors for ``layer_idx``."""
        k, _ = self._get_kv(layer_idx)
        if k is None or k.numel() == 0:
            return 0
        return int(k.shape[-2])

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append ``(key_states, value_states)`` and optionally evict image KV on dropped layers.

        Note: During the prefill call itself, we return the FULL ``(k_full, v_full)`` so prefill
        image-to-image self-attention runs identically to baseline, while storing the COMPACTED
        (text-only) KV tensor in the cache for all subsequent decode steps!
        """
        q_len = int(key_states.shape[-2])
        was_empty = self.get_physical_seq_length(layer_idx) == 0
        if layer_idx == 0:
            self._logical_seq_len += q_len

        k_out, v_out = super().update(key_states, value_states, layer_idx, cache_kwargs=cache_kwargs)

        if (
            self.auto_evict_after_prefill
            and was_empty
            and self._image_mask is not None
            and self.policy.should_evict_image_kv(layer_idx)
            and int(k_out.shape[-2]) == int(self._image_mask.shape[0])
        ):
            # Return full prefill (k_out, v_out) to this prefill layer's attention call,
            # while immediately compacting the stored KV cache to drop image tokens!
            self._compact_layer_in_cache(layer_idx, k_out, v_out, self._image_mask)
        return k_out, v_out

    def _compact_layer_in_cache(
        self,
        layer_idx: int,
        k_full: torch.Tensor,
        v_full: torch.Tensor,
        image_mask: torch.Tensor,
    ) -> int:
        if layer_idx in self._evicted_layers:
            return 0
        n_total = int(k_full.shape[-2])
        if image_mask.shape[0] > n_total:
            raise ValueError(f"image_mask len {image_mask.shape[0]} exceeds KV len {n_total}")
        keep_mask = torch.ones(n_total, dtype=torch.bool, device=k_full.device)
        keep_mask[: image_mask.shape[0]] = ~image_mask.to(device=k_full.device)
        keep_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
        n_evicted = int(n_total - keep_idx.shape[0])
        if n_evicted <= 0:
            return 0
        k_kept = k_full.index_select(-2, keep_idx).contiguous()
        v_kept = v_full.index_select(-2, keep_idx).contiguous()
        self._set_kv(layer_idx, k_kept, v_kept)
        self._evicted_layers.add(layer_idx)
        self._evicted_token_counts[layer_idx] = n_evicted
        bytes_freed = (k_full.numel() - k_kept.numel()) * k_full.element_size() + (
            v_full.numel() - v_kept.numel()
        ) * v_full.element_size()
        self._evicted_bytes_total += int(bytes_freed)
        return n_evicted

    def evict_image_tokens(self, image_mask: torch.Tensor | None = None) -> dict[str, Any]:
        """Explicitly evict image KV entries from all ``policy.drop_layers`` after prefill."""
        if image_mask is not None:
            self.set_image_mask(image_mask)
        if self._image_mask is None:
            raise ValueError("image_mask must be set before calling evict_image_tokens()")
        n_layers = self._num_stored_layers()
        newly_evicted = 0
        for layer_idx in range(n_layers):
            if not self.policy.should_evict_image_kv(layer_idx):
                continue
            k, v = self._get_kv(layer_idx)
            if k is None or v is None:
                continue
            newly_evicted += self._compact_layer_in_cache(layer_idx, k, v, self._image_mask)
        return {
            "newly_evicted_layer_tokens": newly_evicted,
            "evicted_layers": list(self.evicted_layers),
            "evicted_bytes": self.evicted_bytes(),
            "active_bytes": self.active_bytes(),
            "effective_reduction_ratio": self.effective_reduction_ratio(),
        }

    def active_bytes(self) -> int:
        total = 0
        for i in range(self._num_stored_layers()):
            k, v = self._get_kv(i)
            if k is not None:
                total += k.numel() * k.element_size()
            if v is not None:
                total += v.numel() * v.element_size()
        return int(total)

    def evicted_bytes(self) -> int:
        return int(self._evicted_bytes_total)

    def effective_reduction_ratio(self) -> float:
        act = self.active_bytes()
        if act <= 0:
            return 1.0
        return float(act + self._evicted_bytes_total) / float(act)

    def summary(self) -> dict[str, Any]:
        n_stored = self._num_stored_layers()
        phys_lens = [self.get_physical_seq_length(i) for i in range(n_stored)]
        act = self.active_bytes()
        ev = self.evicted_bytes()
        return {
            "mode": self.policy.mode,
            "n_layers": self.policy.n_layers,
            "stored_layers": n_stored,
            "logical_seq_len": self._logical_seq_len,
            "evicted_layers": list(self.evicted_layers),
            "min_physical_len": min(phys_lens) if phys_lens else 0,
            "max_physical_len": max(phys_lens) if phys_lens else 0,
            "active_mb": round(act / (1024 * 1024), 4),
            "evicted_mb": round(ev / (1024 * 1024), 4),
            "eviction_pct": round(100.0 * ev / max(1, act + ev), 2),
            "effective_reduction_ratio": round(self.effective_reduction_ratio(), 3),
        }

    # --- Compact Visual Cartridge Persistence (CARTRIDGE-C2 compatible layout) ---

    def save_cartridge(self, output_dir: str | Path, extra_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """Serialize ONLY surviving layer KV tensors + OPTIC-KV policy into a compact cartridge."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, torch.Tensor] = {}
        n_stored = self._num_stored_layers()
        for i in range(n_stored):
            k, v = self._get_kv(i)
            if k is not None and v is not None:
                tensors[f"k.{i}"] = k.detach().cpu().contiguous()
                tensors[f"v.{i}"] = v.detach().cpu().contiguous()
        if self._image_mask is not None:
            tensors["image_mask"] = self._image_mask.detach().cpu().to(torch.uint8).contiguous()

        weights_path = out / "optic_kv_cartridge.safetensors"
        save_file(tensors, str(weights_path))
        meta = {
            "format": "optic_kv_cartridge",
            "version": 1,
            "policy": self.policy.to_dict(),
            "logical_seq_len": self._logical_seq_len,
            "prefill_len": self._prefill_len,
            "evicted_layers": list(self.evicted_layers),
            "evicted_bytes": self._evicted_bytes_total,
            "stored_layers": n_stored,
            "summary": self.summary(),
            "extra": extra_meta or {},
        }
        (out / "optic_kv_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {
            "path": str(out),
            "weights_file": str(weights_path),
            "disk_mb": round(weights_path.stat().st_size / (1024 * 1024), 4),
            "stored_layers": n_stored,
            "evicted_layers": list(self.evicted_layers),
        }

    @classmethod
    def load_cartridge(
        cls,
        cartridge_dir: str | Path,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype | None = None,
    ) -> "OpticKVCache":
        """Reload a persisted OPTIC-KV cartridge onto ``device`` for immediate decode."""
        p = Path(cartridge_dir)
        meta = json.loads((p / "optic_kv_meta.json").read_text(encoding="utf-8"))
        if meta.get("format") != "optic_kv_cartridge":
            raise ValueError(f"Expected optic_kv_cartridge at {cartridge_dir}, got {meta.get('format')}")
        pol_d = meta["policy"]
        policy = OpticKVPolicy(
            n_layers=int(pol_d["n_layers"]),
            drop_layers=tuple(int(x) for x in pol_d["drop_layers"]),
            mode=pol_d.get("mode", "custom"),
            image_token_ids=tuple(int(x) for x in pol_d.get("image_token_ids", ())),
            model_family=str(pol_d.get("model_family", "generic")),
        )
        tensors = load_file(str(p / "optic_kv_cartridge.safetensors"), device=str(device))
        img_mask = tensors["image_mask"].bool() if "image_mask" in tensors else None
        cache = cls(policy=policy, image_mask=img_mask, auto_evict_after_prefill=False)
        n_stored = int(meta["stored_layers"])
        for i in range(n_stored):
            k = tensors[f"k.{i}"]
            v = tensors[f"v.{i}"]
            if dtype is not None:
                k = k.to(dtype=dtype)
                v = v.to(dtype=dtype)
            super(OpticKVCache, cache).update(k, v, i)
        cache._logical_seq_len = int(meta["logical_seq_len"])
        cache._prefill_len = int(meta.get("prefill_len", 0))
        cache._evicted_layers = set(int(x) for x in meta.get("evicted_layers", ()))
        cache._evicted_bytes_total = int(meta.get("evicted_bytes", 0))
        return cache
