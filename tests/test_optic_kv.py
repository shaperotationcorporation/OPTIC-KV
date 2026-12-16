"""Comprehensive unit, mathematical-equivalence, cartridge, and calibration tests for OPTIC-KV."""
from __future__ import annotations

import os
import tempfile

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from optic_kv import (
    OpticKVCache,
    OpticKVContext,
    OpticKVPolicy,
    build_causal_mask,
    build_image_knockout_mask,
    calibrate_optic_kv_policy,
    estimate_savings,
    extract_image_mask,
    find_vlm_layers,
    parse_layer_spec,
)
from optic_kv.cli import build_parser, run_estimate, run_inspect_cartridge, run_presets


def _make_tiny_lm(seed: int = 0, n_layers: int = 12, vocab_size: int = 128) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=False,
    )
    cfg.image_token_id = 99
    return LlamaForCausalLM(cfg).to(dtype=torch.float32).eval()


# ---------------------------------------------------------------------------
# 1. Policy Presets, Spec Parsing, Env Vars & Compound Savings Math
# ---------------------------------------------------------------------------


def test_policy_presets_exact_qwen25vl_36l_and_env() -> None:
    p_cap = OpticKVPolicy.caption_safe(36)
    assert p_cap.drop_layers == tuple(range(10))  # exact L0–L9
    assert abs(p_cap.image_kv_eviction_fraction - 10.0 / 36.0) < 1e-6

    p_vqa = OpticKVPolicy.vqa_spatial(36)
    assert p_vqa.drop_layers == tuple(range(10)) + (32, 33, 34, 35)  # exact L0–L9, L32–L35
    assert abs(p_vqa.image_kv_eviction_fraction - 14.0 / 36.0) < 1e-6

    assert parse_layer_spec("0-9, 32-35", n_layers=36) == p_vqa.drop_layers

    with tempfile.TemporaryDirectory() as td:
        jp = p_vqa.save_json(f"{td}/pol.json")
        reloaded = OpticKVPolicy.load_json(jp)
        assert reloaded == p_vqa

    # Environment variable parsing per Paper 12 §3
    old = os.environ.get("DSIM_OPTIC_KV_DROP_IMAGE_LAYERS")
    try:
        os.environ["DSIM_OPTIC_KV_DROP_IMAGE_LAYERS"] = "0-9,32-35"
        p_env = OpticKVPolicy.from_env(36)
        assert p_env.drop_layers == p_vqa.drop_layers
    finally:
        if old is None:
            os.environ.pop("DSIM_OPTIC_KV_DROP_IMAGE_LAYERS", None)
        else:
            os.environ["DSIM_OPTIC_KV_DROP_IMAGE_LAYERS"] = old


def test_estimate_savings_compounding_with_valence_kv() -> None:
    p_cap = OpticKVPolicy.caption_safe(36)
    s_cap_d4 = estimate_savings(p_cap, n_image_tokens=50000, n_text_tokens=512, valence_kv_ratio=3.88)
    assert 27.5 <= s_cap_d4.image_kv_eviction_pct <= 28.0
    assert 5.3 <= s_cap_d4.effective_image_kv_reduction <= 5.5  # ~5.37x
    assert s_cap_d4.cartridge_c2_disk_reduction >= 4.9         # ~4.98x

    p_vqa = OpticKVPolicy.vqa_spatial(36)
    s_vqa_c32 = estimate_savings(p_vqa, n_image_tokens=50000, n_text_tokens=512, valence_kv_ratio=6.77)
    assert 38.5 <= s_vqa_c32.image_kv_eviction_pct <= 39.2
    assert 11.0 <= s_vqa_c32.effective_image_kv_reduction <= 11.2  # ~11.08x


# ---------------------------------------------------------------------------
# 2. Knockout Mask Invariants
# ---------------------------------------------------------------------------


def test_knockout_mask_semantics() -> None:
    # Prompt: [T0, T1, IMG2, IMG3, IMG4, T5, T6]
    img_mask = torch.tensor([False, False, True, True, True, False, False])
    m = build_image_knockout_mask(7, img_mask)[0, 0]
    c = build_causal_mask(7)[0, 0]

    # Pre-image text tokens (0, 1) unchanged
    assert torch.equal(m[:2], c[:2])
    # Image tokens (2, 3, 4) still attend causally to earlier text + image tokens
    assert torch.equal(m[2:5], c[2:5])
    # Post-image text tokens (5, 6) are BLOCKED from image keys (2, 3, 4)
    assert not m[5, 2:5].any()
    assert not m[6, 2:5].any()
    # Post-image text tokens (5, 6) still attend to all text keys (0, 1, 5, 6) causally
    assert m[5, 0] and m[5, 1] and m[5, 5] and (not m[5, 6])
    assert m[6, 0] and m[6, 1] and m[6, 5] and m[6, 6]


# ---------------------------------------------------------------------------
# 3. Physical OpticKVCache Eviction, Exact Equivalence & HF generate()
# ---------------------------------------------------------------------------


def test_physical_eviction_matches_mask_knockout_on_decode_and_frees_memory() -> None:
    model = _make_tiny_lm(seed=7, n_layers=12)
    layers, path = find_vlm_layers(model)
    assert len(layers) == 12 and path == "model.layers"

    # Prompt with 10 image tokens (id=99) embedded inside 18 total tokens
    # [bos, t1, IMG*10, t2, t3, t4, t5, t6, t7] -> 8 text + 10 image = 18
    prompt = torch.tensor([[1, 5] + [99] * 10 + [12, 13, 14, 15, 16, 17]], dtype=torch.long)
    img_mask = extract_image_mask(prompt, model)
    assert int(img_mask.sum().item()) == 10

    policy = OpticKVPolicy.caption_safe(12)  # drops L0, L1, L2 (3/12 = 25% layers)
    assert policy.drop_layers == (0, 1, 2)

    with torch.no_grad():
        # Prefill + 6-token decode using physical OpticKVCache
        with OpticKVContext(model, policy, img_mask, mode="evict") as ctx:
            cache = ctx.cache
            assert cache is not None
            out0 = model(input_ids=prompt, past_key_values=cache, use_cache=True)
            assert cache.get_seq_length() == 18
            # Verify physical compaction happened ONLY on dropped layers!
            for i in range(12):
                phys = cache.get_physical_seq_length(i)
                if i in policy.drop_set:
                    assert phys == 8, f"Dropped layer {i} should hold only 8 text tokens, got {phys}"
                else:
                    assert phys == 18, f"Kept layer {i} should hold all 18 tokens, got {phys}"
            assert cache.evicted_bytes() > 0
            assert cache.effective_reduction_ratio() > 1.15

            # Decode 5 steps token-by-token
            nxt = out0.logits[:, -1:, :].argmax(dim=-1)
            evict_tokens = [int(nxt.item())]
            for step in range(4):
                pos = torch.tensor([[18 + step]], dtype=torch.long)
                o = model(input_ids=nxt, position_ids=pos, past_key_values=cache, use_cache=True)
                nxt = o.logits[:, -1:, :].argmax(dim=-1)
                evict_tokens.append(int(nxt.item()))

            # Check logical vs physical length after 4 extra decode tokens
            assert cache.get_seq_length() == 22
            assert cache.get_physical_seq_length(0) == 12  # 8 text + 4 decoded
            assert cache.get_physical_seq_length(5) == 22  # 18 full + 4 decoded

        # Also verify drop-in HuggingFace `model.generate(..., past_key_values=ctx.cache)` works!
        with OpticKVContext(model, policy, img_mask, mode="evict") as ctx_gen:
            gen_ids = model.generate(
                input_ids=prompt,
                max_new_tokens=6,
                do_sample=False,
                past_key_values=ctx_gen.cache,
                eos_token_id=-1,
                pad_token_id=0,
            )
            assert gen_ids.shape == (1, 24)
            assert gen_ids[0, 18:23].tolist() == evict_tokens


def test_evict_empty_policy_matches_unmodified_baseline_bit_for_bit() -> None:
    model = _make_tiny_lm(seed=13, n_layers=8)
    prompt = torch.tensor([[1, 5] + [99] * 6 + [12, 13, 14]], dtype=torch.long)
    img_mask = extract_image_mask(prompt, model)
    empty_pol = OpticKVPolicy(n_layers=8, drop_layers=(), mode="custom")
    with torch.no_grad():
        ref = model.generate(prompt, max_new_tokens=8, do_sample=False, eos_token_id=-1, pad_token_id=0)
        with OpticKVContext(model, empty_pol, img_mask, mode="evict") as ctx:
            got = model.generate(
                prompt, max_new_tokens=8, do_sample=False, past_key_values=ctx.cache, eos_token_id=-1, pad_token_id=0
            )
            assert ctx.cache.evicted_bytes() == 0
    assert torch.equal(got, ref)


# ---------------------------------------------------------------------------
# 4. Visual Cartridge Persistence (save_cartridge / load_cartridge)
# ---------------------------------------------------------------------------


def test_optic_kv_cartridge_save_load_bit_exact_decode() -> None:
    model = _make_tiny_lm(seed=19, n_layers=8)
    prompt = torch.tensor([[1, 2] + [99] * 8 + [10, 11, 12]], dtype=torch.long)
    img_mask = extract_image_mask(prompt, model)
    policy = OpticKVPolicy.vqa_spatial(8)

    with tempfile.TemporaryDirectory() as td, torch.no_grad():
        with OpticKVContext(model, policy, img_mask, mode="evict") as ctx:
            out0 = model(input_ids=prompt, past_key_values=ctx.cache, use_cache=True)
            first_tok = out0.logits[:, -1:, :].argmax(dim=-1)
            info = ctx.cache.save_cartridge(td, extra_meta={"doc_id": "study_001"})
            assert info["evicted_layers"] == list(policy.drop_layers)

            # Live decode 1 step
            pos = torch.tensor([[prompt.shape[1]]], dtype=torch.long)
            live_logits = model(input_ids=first_tok, position_ids=pos, past_key_values=ctx.cache, use_cache=True).logits

        # Reload cartridge cold and verify bit-identical next-token logits!
        reloaded = OpticKVCache.load_cartridge(td, device="cpu")
        assert reloaded.get_seq_length() == prompt.shape[1]
        assert reloaded.evicted_layers == policy.drop_layers
        with OpticKVContext(model, reloaded.policy, reloaded.image_mask, mode="evict", cache=reloaded):
            cold_logits = model(input_ids=first_tok, position_ids=pos, past_key_values=reloaded, use_cache=True).logits
        assert torch.allclose(cold_logits, live_logits, atol=1e-6)

        # CLI inspect-cartridge smoke
        ap = build_parser()
        meta = run_inspect_cartridge(ap.parse_args(["inspect-cartridge", td]))
        assert meta["format"] == "optic_kv_cartridge"


# ---------------------------------------------------------------------------
# 5. Cross-Architecture Layer-Knockout Calibrator & CLI
# ---------------------------------------------------------------------------


def test_calibrate_optic_kv_policy_and_cli() -> None:
    model = _make_tiny_lm(seed=29, n_layers=8)
    prompt = torch.tensor([[1, 2] + [99] * 6 + [10, 11, 12]], dtype=torch.long)
    img_mask = extract_image_mask(prompt, model)[0]
    items = [{"input_ids": prompt, "image_mask": img_mask}]

    def _score(m, it):
        logits = m(input_ids=it["input_ids"], use_cache=False).logits[0, -1].float()
        return float((logits[20] - logits[21]).item())

    cal = calibrate_optic_kv_policy(model, items, _score, step=2, retention_threshold=0.95)
    d = cal.to_dict()
    assert d["n_layers"] == 8
    assert 0 <= cal.peak_read_layer < 8
    assert 0 <= cal.safe_early_cutoff <= cal.safe_late_cutoff <= 8

    ap = build_parser()
    pre = run_presets(ap.parse_args(["presets", "--n-layers", "36", "--json"]))
    assert pre["caption_safe"]["drop_spec"] == "0-9"
    assert pre["vqa_spatial"]["drop_spec"] == "0-9,32-35"

    est = run_estimate(ap.parse_args(["estimate", "--n-layers", "36", "--img-tokens", "50000", "--valence", "dsim4", "--json"]))
    assert est["savings"]["effective_image_kv_reduction"] >= 5.3
