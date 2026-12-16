# OPTIC-KV

**Zero-retraining, layer-selective visual KV-cache eviction for Vision-Language Models — freeing 28%–39% of image KV memory immediately after prefill while preserving mid-network visual reading and late free-form captioning.**

---

## What It Does

Vision-Language Models (`Qwen2.5-VL`, `Qwen3-VL`, `InternVL`, `LLaVA`) generate **50,000–300,000 visual tokens** for high-resolution scans, multi-page PDFs, or video streams — quickly exhausting KV-cache memory.

Naive eviction methods assume VLMs read the image in early layers and discard it later. Causal layer-knockout experiments show the **opposite**:
- **Early layers (`~bottom 28%`, e.g. `L0–L9` of 36):** Text queries barely attend to image keys. Evicting image KV here immediately after prefill frees **`~28%`** of visual KV with negligible quality impact.
- **Mid layers (`~28%–64%` depth):** Primary relational and spatial visual reading window (diffuse across attention heads — so eviction is done cleanly per whole layer, never per head).
- **Late layers (`~89%–100%` depth, e.g. `L32–L35` of 36):** Used specifically as a **second re-read for open-ended captioning**. Keep them for captions/reports (`caption_safe`), or evict them too on short-answer VQA, spatial QA, and structured JSON extraction (`vqa_spatial`, freeing **`~39%`** of visual KV).

OPTIC-KV implements this as a drop-in HuggingFace `DynamicCache` subclass (`OpticKVCache`) and non-mutating context manager (`OpticKVContext`) that physically frees visual KV memory, keeps logical RoPE positions exact, persists compact visual KV cartridges to disk, and includes a cross-architecture layer-knockout calibrator for new VLM families.

---

## What It's Useful For

- **Multi-page visual document & PDF RAG:** Fit `1.4×–1.6×` more pages/documents per memory budget (or **`5.4×–11.1×`** when compounded with 4-bit / 3-bit rotated KV compression).
- **Medical imaging & high-res scan analysis:** Serve multi-slice studies or high-resolution images without out-of-memory errors during long report generation.
- **Live video-stream QA:** Maintain longer rolling frame windows in memory at lower decode latency.
- **Reusable visual KV cartridges:** Pre-compute and save visual-document KV caches omitting evicted layers for smaller disk footprint and fast cold reload.

---

## Benchmarks

| Policy / Configuration | Visual KV Freed | Quality Retention | Compounded Reduction w/ Rotated KV Compression |
|---|---|---|---|
| **`caption_safe`** *(default, drops early ~28% layers)* | **`27.8%`** (`1.38×` standalone) | **`96%–97%`** natural COCO caption & VQAv2 parity | **`5.37×`** (w/ 4-bit KV) — **`9.37×`** (w/ 3/2-bit KV) |
| **`vqa_spatial`** *(drops early + late ~39% layers)* | **`38.9%`** (`1.64×` standalone) | **`100%`** spatial/color QA; **`77.1 vs 76.9`** VQAv2 | **`6.35×`** (w/ 4-bit KV) — **`11.08×`** (w/ 3/2-bit KV) |
| **Visual Cartridge Persistence** *(omits evicted image blocks)* | Additional **`28%`** disk savings | **`0.000000`** max logit diff on cold reload | **`4.98×`** total disk reduction (w/ `3.6×` base cartridge) |

*Note: Default cutoffs (`0–9` / `0–9,32–35` on 36L models) are calibrated on `Qwen2.5-VL` and scale proportionally with depth; use `calibrate_optic_kv_policy()` to lock exact boundaries on other VLM families.*

---

## Installation

```bash
pip install -e .
pip install -e ".[dev]"   # pytest
```

Requires Python `>= 3.10`, PyTorch `>= 2.4`, `transformers >= 4.45` (supports both `4.x` and `5.x` `DynamicCache`), and `safetensors >= 0.4`.

---

## Quickstart

### 1. Drop-In Physical Eviction in HuggingFace `transformers`

```python
from optic_kv import OpticKVContext, OpticKVPolicy, extract_image_mask

policy = OpticKVPolicy.caption_safe(n_layers=36)
# Or configure via env: DSIM_OPTIC_KV_DROP_IMAGE_LAYERS="0-9" (or "0-9,32-35")
# policy = OpticKVPolicy.from_env(n_layers=36)

image_mask = extract_image_mask(input_ids, model)

with OpticKVContext(model, policy, image_mask, mode="evict") as ctx:
    out_ids = model.generate(
        **inputs,
        max_new_tokens=128,
        past_key_values=ctx.cache,
    )
    print(ctx.cache.summary())
    # Save ONLY surviving KV layers as a compact reloadable cartridge:
    ctx.cache.save_cartridge("./cartridges/doc_001")
```

### 2. Calibrate Boundaries for Any New VLM Family

```python
from optic_kv import calibrate_optic_kv_policy

result = calibrate_optic_kv_policy(model, items, score_fn, step=2, retention_threshold=0.95)
result.caption_safe_policy.save_json("./policies/my_vlm_caption_safe.json")
```

### 3. CLI

```bash
optic-kv presets --n-layers 36
optic-kv estimate --n-layers 36 --img-tokens 150000 --mode caption_safe --valence dsim4
optic-kv inspect-cartridge ./cartridges/doc_001
```

---

## Testing

```bash
PYTHONPATH=src pytest -v
```

## License

MIT — see [`LICENSE`](./LICENSE).
