"""OPTIC-KV layer-selective eviction policies, environment parsing, and memory-savings math.

Grounded in empirical VLM causal knockout experiments (exp230–exp234, SRC-APP-12):
  - Early layers (L0..~0.28L, e.g. L0–L9 of 36 on Qwen2.5-VL): text queries barely read image keys;
    evicting image KV immediately after prefill frees ~28% visual KV at 96–97% VQAv2 & COCO caption parity.
  - Mid-network visual read window (~0.28L..0.64L, peaking at L21): diffuse relational reading across heads;
    MUST be kept (and evictions must be whole-layer, never per-head).
  - Late caption re-read window (~0.89L..L-1, e.g. L32–L35 of 36): required for free-form captioning,
    optional for short-answer VQA / spatial QA / JSON extraction (dropping frees ~39% visual KV).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

EvictionMode = Literal["caption_safe", "vqa_spatial", "custom"]

# Verified DSIM-KV (VALENCE-KV) physical KV compression multipliers for compounding estimates
VALENCE_KV_RATIOS: dict[str, float] = {
    "bf16": 1.0,
    "dsim4": 3.88,
    "dsim3_2_causal": 6.77,
}


def parse_layer_spec(spec: str, n_layers: int | None = None) -> tuple[int, ...]:
    """Parse a compact layer specification like ``'0-9'`` or ``'0-9,32-35'`` into sorted unique indices."""
    text = (spec or "").strip()
    if not text:
        return ()
    out: set[int] = set()
    for part in text.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if hi < lo:
                raise ValueError(f"Invalid descending layer range {tok!r}")
            for i in range(lo, hi + 1):
                out.add(i)
        else:
            out.add(int(tok))
    if n_layers is not None:
        bad = [i for i in out if i < 0 or i >= n_layers]
        if bad:
            raise ValueError(f"Layer indices {bad} out of range for n_layers={n_layers}")
    return tuple(sorted(out))


def format_layer_spec(layers: tuple[int, ...] | list[int]) -> str:
    """Format sorted layer indices into a compact range spec like ``'0-9,32-35'``."""
    vals = sorted(set(int(x) for x in layers))
    if not vals:
        return ""
    ranges: list[str] = []
    start = prev = vals[0]
    for v in vals[1:]:
        if v == prev + 1:
            prev = v
        else:
            ranges.append(f"{start}-{prev}" if prev > start else str(start))
            start = prev = v
    ranges.append(f"{start}-{prev}" if prev > start else str(start))
    return ",".join(ranges)


@dataclass(frozen=True)
class OpticKVPolicy:
    """Layer-selective image-KV eviction policy for Vision-Language Models."""

    n_layers: int
    drop_layers: tuple[int, ...]
    mode: EvictionMode = "caption_safe"
    image_token_ids: tuple[int, ...] = ()
    model_family: str = "generic"

    def __post_init__(self) -> None:
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}")
        cleaned = tuple(sorted(set(int(i) for i in self.drop_layers)))
        for idx in cleaned:
            if idx < 0 or idx >= self.n_layers:
                raise ValueError(f"drop layer {idx} out of range [0, {self.n_layers - 1}]")
        object.__setattr__(self, "drop_layers", cleaned)
        object.__setattr__(self, "image_token_ids", tuple(int(t) for t in self.image_token_ids))

    @property
    def drop_set(self) -> frozenset[int]:
        return frozenset(self.drop_layers)

    @property
    def keep_layers(self) -> tuple[int, ...]:
        ds = self.drop_set
        return tuple(i for i in range(self.n_layers) if i not in ds)

    @property
    def image_kv_eviction_fraction(self) -> float:
        return float(len(self.drop_layers)) / float(self.n_layers)

    def should_evict_image_kv(self, layer_idx: int) -> bool:
        return int(layer_idx) in self.drop_set

    @classmethod
    def caption_safe(
        cls,
        n_layers: int,
        *,
        early_fraction: float = 10.0 / 36.0,
        image_token_ids: tuple[int, ...] = (),
        model_family: str = "qwen2.5-vl",
    ) -> "OpticKVPolicy":
        """Default general/caption-safe policy: evicts early layers (L0–L9 on 36L, ~28% image KV).

        Preserves both mid-network visual reading (L10–L23, peaking at L21) and late free-form
        caption re-read (L31–L35). Verified at 96–97% natural VQAv2 & COCO caption parity (exp234).
        """
        n_early = max(0, min(n_layers - 1, int(math.floor(n_layers * early_fraction + 1e-9))))
        return cls(
            n_layers=n_layers,
            drop_layers=tuple(range(n_early)),
            mode="caption_safe",
            image_token_ids=image_token_ids,
            model_family=model_family,
        )

    @classmethod
    def vqa_spatial(
        cls,
        n_layers: int,
        *,
        early_fraction: float = 10.0 / 36.0,
        late_keep_fraction: float = 32.0 / 36.0,
        image_token_ids: tuple[int, ...] = (),
        model_family: str = "qwen2.5-vl",
    ) -> "OpticKVPolicy":
        """Aggressive short-VQA / spatial / JSON policy: evicts early + late layers (~39% image KV).

        On 36-layer Qwen2.5-VL this drops L0–L9 and L32–L35, keeping L10–L31.
        Verified at 100/100/100% spatial/color/description QA and 77.1 vs 76.9 VQAv2 (exp231/234).
        Not recommended for open-ended free-form image captioning (which uses L32–L35 re-read).
        """
        n_early = max(0, min(n_layers - 1, int(math.floor(n_layers * early_fraction + 1e-9))))
        late_start = max(n_early + 1, min(n_layers, int(round(n_layers * late_keep_fraction))))
        drop = tuple(range(n_early)) + tuple(range(late_start, n_layers))
        return cls(
            n_layers=n_layers,
            drop_layers=drop,
            mode="vqa_spatial",
            image_token_ids=image_token_ids,
            model_family=model_family,
        )

    @classmethod
    def from_spec(
        cls,
        n_layers: int,
        spec: str,
        *,
        image_token_ids: tuple[int, ...] = (),
        model_family: str = "custom",
    ) -> "OpticKVPolicy":
        return cls(
            n_layers=n_layers,
            drop_layers=parse_layer_spec(spec, n_layers=n_layers),
            mode="custom",
            image_token_ids=image_token_ids,
            model_family=model_family,
        )

    @classmethod
    def from_env(
        cls,
        n_layers: int,
        *,
        image_token_ids: tuple[int, ...] = (),
        default_mode: EvictionMode = "caption_safe",
    ) -> "OpticKVPolicy":
        """Build policy from ``DSIM_OPTIC_KV_DROP_IMAGE_LAYERS`` or ``DSIM_OPTIC_KV_MODE``."""
        spec = os.environ.get("DSIM_OPTIC_KV_DROP_IMAGE_LAYERS", "").strip()
        if spec:
            return cls.from_spec(n_layers, spec, image_token_ids=image_token_ids)
        mode = os.environ.get("DSIM_OPTIC_KV_MODE", default_mode).strip().lower()
        if mode == "vqa_spatial":
            return cls.vqa_spatial(n_layers, image_token_ids=image_token_ids)
        if mode in ("off", "none", "disabled"):
            return cls(n_layers=n_layers, drop_layers=(), mode="custom", image_token_ids=image_token_ids)
        return cls.caption_safe(n_layers, image_token_ids=image_token_ids)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["drop_spec"] = format_layer_spec(self.drop_layers)
        d["image_kv_eviction_pct"] = round(100.0 * self.image_kv_eviction_fraction, 2)
        return d

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> "OpticKVPolicy":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            n_layers=int(d["n_layers"]),
            drop_layers=tuple(int(x) for x in d["drop_layers"]),
            mode=d.get("mode", "custom"),
            image_token_ids=tuple(int(x) for x in d.get("image_token_ids", ())),
            model_family=str(d.get("model_family", "generic")),
        )


@dataclass(frozen=True)
class OpticKVSavings:
    """Memory and NVMe cartridge savings breakdown for an OPTIC-KV policy."""

    n_layers: int
    dropped_layers: int
    kept_layers: int
    n_image_tokens: int
    n_text_tokens: int
    image_kv_eviction_pct: float
    total_kv_eviction_pct: float
    valence_kv_ratio: float
    effective_image_kv_reduction: float
    effective_total_kv_reduction: float
    bf16_image_kv_mb: float
    optic_image_kv_mb: float
    compounded_image_kv_mb: float
    cartridge_c2_disk_reduction: float


def estimate_savings(
    policy: OpticKVPolicy,
    *,
    n_image_tokens: int,
    n_text_tokens: int = 512,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    bytes_per_elem: int = 2,
    valence_kv_ratio: float = 1.0,
    cartridge_c2_base_ratio: float = 3.6,
) -> OpticKVSavings:
    """Compute exact physical VRAM and NVMe cartridge savings for ``policy``.

    Compounds cleanly with VALENCE-KV (``valence_kv_ratio=3.88`` for DSIM-4 or ``6.77`` for Causal DSIM-3/2)
    and CARTRIDGE-C2 (``3.6x`` base NVMe compression).
    """
    n_img = max(0, int(n_image_tokens))
    n_txt = max(0, int(n_text_tokens))
    L = policy.n_layers
    L_drop = len(policy.drop_layers)
    L_keep = L - L_drop
    per_tok_per_layer_bytes = 2 * num_kv_heads * head_dim * bytes_per_elem  # K + V

    bf16_img_bytes = L * n_img * per_tok_per_layer_bytes
    bf16_tot_bytes = L * (n_img + n_txt) * per_tok_per_layer_bytes

    optic_img_bytes = L_keep * n_img * per_tok_per_layer_bytes
    optic_tot_bytes = optic_img_bytes + L * n_txt * per_tok_per_layer_bytes

    v_ratio = max(1.0, float(valence_kv_ratio))
    comp_img_bytes = optic_img_bytes / v_ratio
    comp_tot_bytes = optic_tot_bytes / v_ratio

    img_evict_frac = 1.0 - (optic_img_bytes / max(1, bf16_img_bytes)) if n_img > 0 else 0.0
    tot_evict_frac = 1.0 - (optic_tot_bytes / max(1, bf16_tot_bytes)) if (n_img + n_txt) > 0 else 0.0

    eff_img_red = bf16_img_bytes / max(1e-9, comp_img_bytes) if n_img > 0 else 1.0
    eff_tot_red = bf16_tot_bytes / max(1e-9, comp_tot_bytes) if (n_img + n_txt) > 0 else 1.0

    # CARTRIDGE-C2 omits evicted layers' image blocks on NVMe
    cart_red = float(cartridge_c2_base_ratio) / max(1e-9, (1.0 - img_evict_frac))

    mb = 1024.0 * 1024.0
    return OpticKVSavings(
        n_layers=L,
        dropped_layers=L_drop,
        kept_layers=L_keep,
        n_image_tokens=n_img,
        n_text_tokens=n_txt,
        image_kv_eviction_pct=round(100.0 * img_evict_frac, 2),
        total_kv_eviction_pct=round(100.0 * tot_evict_frac, 2),
        valence_kv_ratio=round(v_ratio, 3),
        effective_image_kv_reduction=round(eff_img_red, 2),
        effective_total_kv_reduction=round(eff_tot_red, 2),
        bf16_image_kv_mb=round(bf16_img_bytes / mb, 2),
        optic_image_kv_mb=round(optic_img_bytes / mb, 2),
        compounded_image_kv_mb=round(comp_img_bytes / mb, 2),
        cartridge_c2_disk_reduction=round(cart_red, 2),
    )
