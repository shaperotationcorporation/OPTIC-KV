# OPTIC-KV

**Free 28%–39% of Vision-Language Model image memory right after prefill — with zero retraining, drop-in HuggingFace support, and no quality collapse on captions or VQA.**

---

## What It Does

Vision-Language Models (`Qwen2.5-VL`, `Qwen3-VL`, `InternVL`, `LLaVA`) burn through memory fast: a single high-resolution medical scan, 100-page scanned PDF, or live video stream can turn into **50,000–300,000 visual tokens** in the KV cache before the model writes a single word.

Most visual-memory tricks guess that models look at the image in their earliest layers and then stop needing it. Testing the layers directly reveals the **exact opposite**:

1. **Early layers (bottom ~28%) barely look at the image at all.** You can throw away the image cache on those layers the moment prefill finishes and keep **`96%–97%`** quality on both VQA and natural image captions.
2. **Middle layers do the real visual reading.** Keeping these whole layers intact preserves spatial, color, and relational understanding.
3. **Final layers (~top 11%) act as a second look for free-form captions.** Keep them when writing descriptions or reports (`caption_safe`, freeing **`~28%`**), or drop them too when you only need short answers, spatial QA, or structured JSON (`vqa_spatial`, freeing **`~39%`**).

**OPTIC-KV** wraps this in a drop-in HuggingFace cache (`OpticKVCache`) and context manager (`OpticKVContext`) that physically frees image memory on dropped layers, keeps all text tokens and positions exact, saves compact reloadable visual caches to disk, and includes an automatic calibrator for new VLM families.

---

## What It's Useful For

- **Multi-page scanned PDFs & visual document RAG:** Fit `1.4×–1.6×` more pages in memory out of the box — or **`5.4×–11.1×`** when stacked with 4-bit / 3-bit KV compression.
- **Medical imaging & high-res scans:** Serve multi-slice studies and gigapixel crops without running out of memory during long report generation.
- **Rolling video-stream QA:** Keep longer live video windows in memory with lower decode latency.
- **Instant document reload:** Save pre-processed visual document caches to disk without the evicted layers, cutting disk size and reloading with zero output drift.

---

## Benchmarks

| Mode | Visual KV Freed | Quality Retention | Stacked w/ Rotated KV Compression |
|---|---|---|---|
| **`caption_safe`** *(default — drops early ~28% of layers)* | **`27.8%`** (`1.38×` standalone) | **`96%–97%`** natural COCO caption & VQAv2 parity | **`5.37×`** (4-bit KV) — **`9.37×`** (3/2-bit KV) |
| **`vqa_spatial`** *(drops early + late ~39% of layers)* | **`38.9%`** (`1.64×` standalone) | **`100%`** spatial/color QA; **`77.1 vs 76.9`** VQAv2 | **`6.35×`** (4-bit KV) — **`11.08×`** (3/2-bit KV) |
| **Saved Visual Cartridges** *(skips evicted image layers)* | Extra **`28%`** disk savings | **`0.000000`** max logit diff on cold reload | **`4.98×`** total disk reduction |

*Default layer cutoffs are calibrated on `Qwen2.5-VL` and scale automatically with model depth. For other VLM families, run `calibrate_optic_kv_policy()` once to lock the exact safe window.*

---

## Installation

```bash
pip install -e .
pip install -e ".[dev]"   # pytest
```

Requires Python `>= 3.10`, PyTorch `>= 2.4`, `transformers >= 4.45` (works on both `4.x` and `5.x`), and `safetensors >= 0.4`.

---

## Quickstart

### 1. Drop-In Memory Savings in HuggingFace `transformers`

```python
from optic_kv import OpticKVContext, OpticKVPolicy, extract_image_mask

policy = OpticKVPolicy.caption_safe(n_layers=36)
# Or configure via env var: DSIM_OPTIC_KV_DROP_IMAGE_LAYERS="0-9" (or "0-9,32-35")
# policy = OpticKVPolicy.from_env(n_layers=36)

image_mask = extract_image_mask(input_ids, model)

with OpticKVContext(model, policy, image_mask, mode="evict") as ctx:
    out_ids = model.generate(
        **inputs,
        max_new_tokens=128,
        past_key_values=ctx.cache,
    )
    print(ctx.cache.summary())
    # Persist ONLY surviving layers as a compact reloadable visual cartridge:
    ctx.cache.save_cartridge("./cartridges/doc_001")
```

### 2. Auto-Calibrate Safe Layers for Any New VLM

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
